"""Bucking, chromatic and finite-angle fit of the wound objective and projector."""
from __future__ import annotations

from pathlib import Path
import argparse
import json

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from temsim.fem import image_cartridge as mc, image_column as ic, projector_calibration as ca
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.physics.fei_tip_transport import REST_EV
from temsim.fem.resources import limit_worker
from temsim.paths import project_root
if __package__:
    from .cartridge_fields import load
    from .image_band_fit import initial, normalize, evaluate, ImagingFit, refine
    from .image_chromatic_mesh import chromatic_terms
    from .image_chromatic_fit import tune
else:
    from cartridge_fields import load
    from image_band_fit import initial, normalize, evaluate, ImagingFit, refine
    from image_chromatic_mesh import chromatic_terms
    from image_chromatic_fit import tune


def starting():
    profile = load_profile(default_fem_profile())
    previous = load_profile(project_root()/"configs/physics/normal_projector_chromatic.json")
    ol = previous["objective_A"]
    entry = previous["branches"][0]
    g = mc.aperture(ic.geometry(profile,"camera",shield=True,auxiliary=True))
    base = ic.blank(profile,g,ol,untrimmed=True)
    ref = ic.blank(profile,g,ol,coefficients=entry["post_axis_T"])
    return base,ref,ol,g,entry


def design(base,ref,ol,local,energy,*,leak_tol=1.e-4,drive=180.,penalty=.001,seed=None,zoom=1.,cubic=1.):
    """Hold the first-order transfer and a Hamiltonian estimate of the cubic term.

    Scale the search using the upstream Gram matrix so high-gain upstream
    combinations remain resolved, including a separate specimen constraint.
    """
    n=330
    z = base.z_mm[:n]-base.z_mm[0]
    w = CubicSpline(base.radii_mm**2,np.eye(len(base.radii_mm)))(0.,1)
    _,terms = mc.profiles(base,ol,local)
    B = terms[:n].copy()
    B[:,:,0] += base.bz_t_per_a_r[:n,:13,0]*ol
    target = ref.bz_t_per_a_r[:n,:13,0]*ol
    f = c*.001/np.sqrt(energy*(energy+2.*REST_EV))
    h = np.diff(z)
    mid = z[1:]-.5*h
    path = np.empty((len(h),4))

    def model(tube):
        ax = tube[:,0]*f*.5
        der = .25*f*np.einsum("irk,r->ik",tube,w[:13])
        spline=CubicSpline(z,ax,axis=0)
        lo=spline(mid-h*np.sqrt(3)/6.)
        hi=spline(mid+h*np.sqrt(3)/6.)
        def calc(v):
            _,b,_,p=ca._integrate(h,*ca._strength(lo@v,hi@v),1.,path)
            k, dk = ax[1:]@v, der[1:]@v
            R,D=path[:,1],path[:,3]
            cs=(.5*(D*D+k*k*R*R)**2+4.*k*dk*R**4)@h+.25*h[0]
            chrom=(2.*(k*R)**2)@h
            return np.array([b,p,cs,chrom])
        return calc

    goal = model(target[...,None])(np.ones(1))
    goal[:3] *= [zoom,zoom,cubic]
    rows = (local["offset_mm"]<=0.)&(local["offset_mm"]>=-11.)
    L = local["coils"][rows,0]
    d = ol*(local["main"]-local["bare"])[rows,0]
    A = np.vstack([L/leak_tol/3.,np.eye(len(mc.COILS))/drive])
    b = np.r_[-d/leak_tol/3.,np.zeros(len(mc.COILS))]
    U,S,V = np.linalg.svd(A,full_matrices=False)
    Q = V.T/S
    shift=Q@(U.T@b)
    Q /= drive/5.
    scaled = np.concatenate([(B[:,:,0]+B[:,:,1:]@shift)[:,:,None],B[:,:,1:]@Q],axis=2)
    calc=model(scaled)
    def measure(v):
        peak = np.max(abs(scaled[:,0,0]+scaled[:,0,1:]@v))
        if peak>8.:
            return np.r_[goal[:3]+1., (peak-8.)**2+20.]
        return calc(np.r_[1.,v])

    def eq(v):
        return np.r_[(measure(v)[:3]-goal[:3])*[1.,40.,1.], (L[-1]@(shift+Q@v)+d[-1])/leak_tol]

    def objective(v):
        return measure(v)[3]+penalty*(v@v)*(5./drive)**2

    from scipy.optimize import least_squares
    if seed is None:
        Tc=scaled[:,0]
        H = np.vstack([Tc[:,1:],np.eye(len(shift))*.016])
        aim = np.interp(z/zoom,z,target[:,0],right=0.)/zoom
        start = np.linalg.lstsq(H,np.r_[aim-Tc[:,0],np.zeros(len(shift))],rcond=None)[0]
        radius=np.max(abs(Tc[:,1:]@start))
        start*=min(1.,3.5/radius)
    else:
        start = np.linalg.solve(Q,seed-shift)

    def residual(v):
        a=measure(v)
        c3=(a[2]-goal[2])
        return np.r_[(a[:2]-goal[:2])*[gain, gain*12.], c3*min(gain,3.),
                     (L[-1]@(shift+Q@v)+d[-1])/leak_tol, np.sqrt(a[3]),
                     v*(penalty**.5*5./drive)]

    for gain in (1.,7.,100.):
        sol = least_squares(residual,start,max_nfev=45,ftol=1.e-9,diff_step=1.e-5)
        start=sol.x
    opt=minimize(objective,start,method="SLSQP",constraints=[dict(type="eq",fun=eq)],
                 options=dict(ftol=3.e-9,maxiter=230,eps=2.e-6))
    # Remove residual defocus at fixed coil geometry after the regularised search.
    for _ in range(8):
        f0=eq(opt.x)
        if np.max(abs(f0))<1.e-8:
            break
        step=1.e-5
        jac=np.column_stack([(eq(opt.x+h)-eq(opt.x-h))/(2*step) for h in np.eye(len(opt.x))*step])
        opt.x-=np.linalg.lstsq(jac,f0,rcond=1.e-10)[0]
    if np.max(abs(eq(opt.x)))>1.e-6:
        raise ValueError("Could not restore the magnetic transfer and specimen field")
    amps=shift+Q@opt.x
    result = measure(opt.x)
    leak = d+L@amps
    data = dict(ampere=dict(zip(mc.COILS,amps,strict=True)),reference=goal.tolist(),
                optimized=result.tolist(),peak_A=float(abs(amps).max()),rms_A=float(np.mean(amps**2)**.5),
                peak_upstream_T=float(abs(leak).max()),sample_T=float(leak[-1]),
                peak_Bz_T=float(abs(B[:,0,0]+B[:,0,1:]@amps).max()),iterations=opt.nit,
                mismatch=eq(opt.x).tolist(),status=opt.message,drive_scale_A=drive,penalty=penalty,leak_scale_T=leak_tol)
    return data


def diffraction(basis,config):
    """Fit a separate low-leakage setting with the transverse multipoles off."""
    fields,info,local=basis
    profile=load_profile(default_fem_profile())
    ol=config["objective_A"]
    z=local["offset_mm"]
    up=(z>=-12.)&(z<=0.)
    down=(z>0.)&(z<=15.)
    T=local["coils"][:,0]
    d=ol*(local["main"]-local["bare"])[:,0]
    weights=np.where(z[up]==0.,1.e7,1.e4)
    matrix=np.vstack((T[up]*weights[:,None],T[down],.001*np.eye(len(mc.COILS))))
    target=np.r_[-d[up]*weights,-d[down],np.zeros(len(mc.COILS))]
    drives=dict(zip(mc.COILS,np.linalg.lstsq(matrix,target,rcond=None)[0],strict=True))
    results={}
    for entry in config["branches"][1:]:
        receiver=entry["detector"]
        g=mc.aperture(ic.geometry(profile,receiver,shield=True,auxiliary=True))
        base=mc.apply(ic.blank(profile,g,ol,untrimmed=True),ol,drives,local)
        entry.update(cartridge_A=drives,trim_rad=dict(HX1=0.,HX2=0.))
        entry["insert_A"].update(HX1=0.,HX2=0.)
        field=ic.with_transfer(base,ol,{k:entry["insert_A"][k] for k in ic.ROUND},joint=(fields,info))
        sol=ca.calibrate(field,g,"diffraction",objective_a=ol,drives=entry["drives_A"],target=50.)
        entry["drives_A"]={k:a for k,a in sol.currents_a.items() if k!="OL"}
        results[receiver]=sol.report()
    return results


def return_check(base,ol,local,amps,*,additional_T=0.):
    """First-order sensitivity of the frozen incident rays to unwindowed leakage.

    Integrate from the sample out to the upstream OL entrance. The matrix
    M_new^{-1} M_reference maps the nominal sample state to the perturbed
    sample state for identical entrance conditions in the rotating frame.
    """
    z = local["offset_mm"]
    active = (z<=0.)&(z>=-12.)
    d = -z[active][::-1]
    field = np.interp(d,base.z_mm-base.z_mm[0],base.bz_t_per_a[:,0]*ol)
    response = (ol*(local["main"]-local["bare"])[:,0]+local["coils"][:,0]@amps+additional_T)[active][::-1]
    f = c*.001/np.sqrt(300000.*(300000.+2.*REST_EV))*.5
    def system(b):
        h = np.diff(d)
        mid = d[1:]-.5*h
        sp = CubicSpline(d,b*f)
        mat = ca._integrate(h,*ca._strength(sp(mid-h*np.sqrt(3)/6),sp(mid+h*np.sqrt(3)/6)),
                            1.,np.empty((0,4)))
        return np.asarray(mat).reshape(2,2)
    ref=system(field)
    new=system(field+response)
    shift=np.linalg.solve(new,ref)
    return dict(relative_map=shift.tolist(),angular_displacement_pm=abs(shift[0,1])*np.sin(.030)*1.e9,
                rotation_rad=np.trapezoid(f*response,d),
                scope="Paraxial effect on a 30 mrad nominal ray focused at the specimen. "
                      "The upstream OL field is taken by reflection over 12 mm. The actual incident beam is frozen.")


def compensate(base,ol,local,amps,*,target=None):
    """Balance the upstream paraxial transfer against the frozen excitation."""
    ids=np.flatnonzero(local["offset_mm"]==0.)
    if len(ids)!=1:
        raise ValueError("Missing centre plane")
    centre=ids[0]
    ix,tube=mc.profiles(base,ol,local)
    n=345
    z0=base.z_mm[:n]-base.z_mm[0]
    tube=tube[:n].copy()
    tube[:,:,0]+=base.bz_t_per_a_r[:n,:13,0]*ol
    w=CubicSpline(base.radii_mm**2,np.eye(len(base.radii_mm)))(0.,1)
    f=c*.001/np.sqrt(300000.*(300000.+2.*REST_EV))
    h0=np.diff(z0)
    mid=z0[1:]-.5*h0
    k=tube[:,0]*f*.5
    kp=.25*f*np.einsum("irk,r->ik",tube,w[:13])
    sp=CubicSpline(z0,k,axis=0)
    lo,hi=sp(mid-h0*np.sqrt(3)/6.),sp(mid+h0*np.sqrt(3)/6.)
    path=np.empty((len(h0),4))
    def output(a):
        v=np.r_[1.,a]
        _,b,_,p=ca._integrate(h0,*ca._strength(lo@v,hi@v),1.,path)
        d,r=path[:,3],path[:,1]
        w=k[1:]@v
        cs=(.5*(d*d+w*w*r*r)**2+4.*w*(kp[1:]@v)*r**4)@h0
        return np.array([b,p,cs])
    if target is None:
        goal=output(amps)
    elif isinstance(target,str) and target=='measure':
        return output(amps)
    else:
        goal=target
    def error(a):
        r=return_check(base,ol,local,a)
        m=np.asarray(r["relative_map"])-np.eye(2)
        return np.r_[m[0,1],m[0,0],m[1,0],r["rotation_rad"],
                     (ol*(local["main"]-local["bare"])[centre,0]+local["coils"][centre,0]@a), (output(a)-goal)*.001]

    cols=local["coils"]
    z=local["offset_mm"]
    up=(z<=0.)&(z>=-12.)
    down=(z>0.)&(z<=15.)
    weights=np.vstack([cols[up,0]*2000.,cols[down,0],np.eye(len(amps))*.0005])
    _,s,v=np.linalg.svd(weights,full_matrices=False)
    Q=v.T/s
    a=amps.copy()
    for _ in range(7):
        b=error(a)
        if np.linalg.norm(b)<1.e-12:
            break
        h=.002
        j=np.column_stack([(error(a+h*d)-error(a-h*d))/(2*h) for d in Q.T])
        a-=Q@np.linalg.lstsq(j,b,rcond=1.e-9)[0]
    return a


def recalibrate(base,ol,refined,original,a):
    """Transfer an actuator setting to the refined grid, then rebalance the upstream map."""
    z=refined["offset_mm"]
    if not np.array_equal(z,original["offset_mm"]):
        raise ValueError("Different field measurement planes")
    def total(fields):
        return (fields["main"]-fields["bare"])*ol+fields["coils"]@a
    d=total(original)-total(refined)
    coils=refined["coils"]
    up=(z>=-12.)&(z<=0.)
    post=(z>0.)&(z<=15.)
    coeff=np.vstack([coils[up,0]*3000.,coils[post,0],coils[post,1]*.5,.00005*np.eye(len(a))])
    rhs=np.r_[d[up,0]*3000.,d[post,0],d[post,1]*.5,np.zeros(len(a))]
    proposal=a+np.linalg.lstsq(coeff,rhs,rcond=None)[0]
    target=compensate(base,ol,original,a,target="measure")
    return compensate(base,ol,refined,proposal,target=target)


def installed():
    return load_profile(project_root()/"configs/physics/normal_projector_cartridge.json")


def validate_mesh(nominal,fine):
    base,ref,ol,g,entry=starting()
    current=installed()["branches"][0]
    x,y=initial(current)
    a=np.array([current["cartridge_A"][key] for key in mc.COILS])
    energy=entry["reference_energy_eV"]
    report=dict(fields=[p[1]["bore_sha256"] for p in (nominal,fine)],
                cartridge_fields=[p[1]["local_sha256"] for p in (nominal,fine)])
    local=fine[2]
    adjusted=recalibrate(base,ol,local,nominal[2],a)
    for key,basis,currents in (("nominal",nominal,a),("fixed",fine,a),("refit",fine,adjusted)):
        winding=dict(zip(mc.COILS,currents,strict=True))
        field=mc.apply(base,ol,winding,basis[2])
        record=dict(cartridge_A=winding,leakage=field.meta["post_objective"]["leakage"],
                    paraxial_return=return_check(base,ol,basis[2],currents))
        study=ImagingFit(field,g,ol,current["hp2_rad"],basis[:2],x,y,energy=energy)
        print(key,record["leakage"]["sample_T"],record["paraxial_return"]["angular_displacement_pm"],flush=True)
        if key=="fixed":
            record["fixed_currents_AB"]=study.endpoint(x,y).tolist()
        else:
            if key=="refit":
                x,y=normalize(base.z_mm,nominal[0],fine[0],x,y)
                y=study.conjugate(x,y)
                record["before_correction"]=evaluate(study,x,y)["axial"]
                x,y,record["cost"]=tune(study,x,y,9,energy_weight=.3,field_weight=.37,c50=1.5,
                                         prior=5.,max_move=.22,second=True)
            record.update(evaluate(study,x,y))
            record["setting"]["cartridge_A"]=winding
            record["terms"]=chromatic_terms(study,x,y)
            print(record["axial"],record["terms"]["abs_Cc_mm"],flush=True)
        report[key]=record
        del study
    return report


def search(nominal):
    """Repeat the constrained winding and multipole fit, independent of the new preset."""
    base,ref,ol,g,entry=starting()
    fields,info,local=nominal
    energy=entry["reference_energy_eV"]
    shape=design(base,ref,ol,local,energy,leak_tol=5.e-6,drive=100.,penalty=.00025,zoom=.8,cubic=1.)
    x,y=initial(entry)
    report=dict(search=shape)
    a=np.array(list(shape["ampere"].values()))
    for key,amps in (("before",a),("balanced",compensate(base,ol,local,a))):
        winding=dict(zip(mc.COILS,amps,strict=True))
        field=mc.apply(base,ol,winding,local)
        study=ImagingFit(field,g,ol,entry["hp2_rad"],(fields,info),x,y,energy=energy)
        y=study.conjugate(x,y)
        if key=="before":
            x,y,report["wide"]=refine(study,x,y,7,wide=True,prior=.65)
            x,y,report["local"]=tune(study,x,y,10,energy_weight=.3,field_weight=.65,c50=1.2,prior=.65,max_move=.8)
        else:
            x,y,report["finish"]=tune(study,x,y,4,energy_weight=.3,field_weight=.37,c50=1.5,
                                       prior=1.5,max_move=.35,second=True)
        result=evaluate(study,x,y)
        result["setting"]["cartridge_A"]=winding
        result["terms"]=chromatic_terms(study,x,y)
        result["return_check"]=return_check(base,ol,local,amps)
        report[key]=result
        del study
    return report


if __name__ == "__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("nominal",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("--refined",type=Path)
    p.add_argument("--diffraction",action="store_true",help="Only fit the two diffraction receivers")
    args=p.parse_args()
    limit_worker()
    data=load(args.nominal)
    if args.diffraction:
        previous=load_profile(project_root()/"configs/physics/normal_projector_chromatic.json")
        result=dict(calibration=diffraction(data,previous),settings=previous["branches"][1:])
    else:
        result=validate_mesh(data,load(args.refined)) if args.refined else search(data)
    with args.output.open("x",encoding="utf8") as stream:
        json.dump(result,stream,allow_nan=False,indent=2)
        stream.write("\n")
