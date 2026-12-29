"""Fit the post-specimen OL harmonics and the simultaneously driven magnetic relay."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize
from scipy.special import i0

from temsim.fem import image_column as ic, projector_calibration as ca, post_objective as trim
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.paths import project_root
from temsim.physics.fei_tip_transport import REST_EV
if __package__:
    from .image_band_fit import initial, study_for, evaluate, load_basis, normalize
else:
    from image_band_fit import initial, study_for, evaluate, load_basis, normalize


def shape(field,energy):
    """Reduce the OL chromatic integral at fixed angular column and cubic proxy.

    The starting field already includes the previous harmonic trim. Stack
    perturbations normalized at the bore wall. B and D are evaluated beyond
    the last active sample. The third-order Hamiltonian is a search proxy
    only. All acceptance measurements use nonlinear finite-angle rays.
    """
    z = field.z_mm[:256]-field.z_mm[0]
    r = field.radii_mm[:13]
    base = field.bz_t_per_a_r[:256,:13,0]*trim.CURRENT_A
    harm = trim.modes(z,r)
    co = np.asarray(trim.COEFFICIENTS_T)
    scl = i0(np.arange(len(co))*np.pi/trim.LENGTH_MM*trim.RADIUS_MM)
    f = c*.001/np.sqrt(energy*(energy+2.*REST_EV))
    h = np.diff(z)
    mid = z[1:]-.5*h
    basis = np.diag(1./scl)
    B=np.concatenate([base[...,None],harm@basis],axis=2)
    ax=B[:,0]*f*.5
    der=.25*f*CubicSpline(r*r,B,axis=1)(0.,1)
    spline=CubicSpline(z,ax,axis=0)
    lo=spline(mid-h*np.sqrt(3)/6.)
    hi=spline(mid+h*np.sqrt(3)/6.)
    path=np.empty((len(h),4))

    def fun(d):
        vec=np.r_[1.,d]
        _,b,_,p=ca._integrate(h,*ca._strength(lo@vec,hi@vec),1.,path)
        k=ax[1:]@vec
        dk=der[1:]@vec
        R,D=path[:,1],path[:,3]
        cs=(.5*(D*D+k*k*R*R)**2+4.*k*dk*R**4)@h+.25*h[0]
        chrom=(2.*(k*R)**2)@h
        return np.array([b,p,cs,chrom])

    start = np.zeros(basis.shape[1])
    f0 = fun(start)
    wall = harm[:,-1]@basis
    axis_delta = harm[:,0]@basis

    def eq(d):
        return (fun(d)[:3]-f0[:3])*np.array([1.,50.,1.])

    def constraints(d):
        p = wall@d+harm[:,-1]@co
        u = axis_delta@d+harm[:,0]@co
        return np.r_[4.5-abs(p),1.5-abs(u)]

    def objective(d):
        return fun(d)[3]+.0002*d@d

    sol = minimize(objective,start,method='SLSQP',
                   constraints=[dict(type='eq',fun=eq),dict(type='ineq',fun=constraints)],
                   options=dict(ftol=1.e-9,maxiter=350))
    if np.max(abs(eq(sol.x)))>1.e-6 or min(constraints(sol.x))< -1.e-6 or fun(sol.x)[3]>=f0[3]:
        raise ValueError("OL shape failed the constrained chromatic search")
    return dict(labels=["B_mm","D","cubic_proxy_mm","chromatic_integral_mm"],previous=f0.tolist(),
                optimized=fun(sol.x).tolist(),coefficients=(co+basis@sol.x).tolist(),
                iterations=sol.nit,termination=sol.message)


def tune(study,x,y,steps=18,*,energy_weight=.9,field_weight=.6,prior=.48,scale=None,max_move=.65,c50=1.0,second=False):
    """Constrain ring displacement, energy response, C50 and translated sites.

    The second pass also penalizes the leading negative sixth harmonic.
    At each candidate restore the signed imaging matrix with ADL and IL,
    then project out the stiffest singular directions before accepting.
    """
    if scale is None:
        scale=np.array([.08,.15,.095,.09,.9,.35,14.,14.,.12,.12,.45,.45])
    six_weight = 1.6 if second else 0.
    retained = 8 if second else 6
    n=5
    phi=np.arange(n)*np.pi*2/(3*n)
    u=np.sin([.012,.018,.023,.027,.030,.034,.030,.030,.030])[:,None]
    sites=np.zeros(len(u),complex)
    sites[-2:]=[1.536,1.536j]
    E=np.full(len(u),study.energy)
    E[6]+=.35
    # Coefficient of (u/.03)**5 in the mean radial object error.
    C=np.linalg.pinv((u[:6]/.030)**np.arange(1,10,2))[2]
    weights=np.array([.08,.16,.27,.5,1.4,.15,energy_weight/.35,field_weight,field_weight])
    def residual(d):
        a=x+scale*d
        b=study.conjugate(a,y)
        e=1000.*study.trial(a,b,u,phi,E[:,None],sites[:,None])
        e[6:]-=e[4]
        term=C@e[:6].mean(axis=1).real
        sixth=(C@np.fft.fft(e[:6],axis=1)[:,-2])/n
        f=e*weights[:,None]/np.sqrt(n)
        return np.r_[f.ravel().view(float), c50*term,six_weight*sixth.real,six_weight*sixth.imag,d*prior]
    d=np.zeros(len(x))
    history=[]
    step=2.e-6
    for it in range(steps):
        f=residual(d)
        jac=np.column_stack([(residual(d+delta)-f)/step for delta in np.eye(len(d))*step])
        U,S,V=np.linalg.svd(jac,full_matrices=False)
        rise=-V.T@((U.T@f)/S)
        norm=np.linalg.norm(f)
        history.append(float(norm))
        print(it,round(norm,5),flush=True)
        delta=rise/max(1.,np.linalg.norm(rise)/max_move)
        for alpha in (1.,.4,.15,.04):
            trial=d+delta*alpha
            try:
                g=residual(trial)
                for k in range(5):
                    correct=-V[:retained].T@((U[:,:retained].T@g)/S[:retained])
                    if np.linalg.norm(correct)<2.e-7:break
                    trial+=correct
                    g=residual(trial)
            except ValueError:
                continue
            if np.linalg.norm(g)<norm:break
        else:break
        d=trial
    a=x+scale*d
    return a,study.conjugate(a,y),history

def verify(study,x,y,coefficients):
    result = evaluate(study,x,y)
    result["setting"]["post_axis_T"] = list(coefficients)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fields",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--search",action="store_true",help="Repeat the nominal constrained fit")
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    filename = "normal_projector_band.json" if args.search else "normal_projector_chromatic.json"
    cfg = load_profile(project_root()/"configs/physics"/filename)
    ol = cfg["objective_A"]
    entry = next(e for e in cfg["branches"] if e["mode"]=="imaging")
    energy = entry["reference_energy_eV"]
    nominal = load_basis(args.fields/"nominal.npz",entry["hp2_rad"],auxiliary=True)
    x,y = initial(entry)
    report = dict(schema="image-chromatic-fit-v1",fields=[nominal[1]["bore_sha256"]])
    if args.search:
        base = ic.blank(profile,ic.geometry(profile,"camera",shield=True,auxiliary=True),ol)
        report["shape"] = shape(base,energy)
        co = report["shape"]["coefficients"]
        study = study_for(profile,ol,nominal,x,y,energy,coefficients=co)
        y = study.conjugate(x,y)
        x,y,report["first"] = tune(study,x,y,4,energy_weight=.36,field_weight=.75,c50=2.4,
                                   prior=.8,max_move=.42)
        x,y,report["second"] = tune(study,x,y,8,energy_weight=.20,field_weight=.43,c50=2.2,
                                    prior=.5,max_move=.32,second=True)
    else:
        fine = load_basis(args.fields/"refined.npz",entry["hp2_rad"],auxiliary=True)
        if fine[1]["unknowns"]<=nominal[1]["unknowns"]:
            raise ValueError("A denser validation mesh is required")
        co = entry["post_axis_T"]
        study = study_for(profile,ol,fine,x,y,energy,coefficients=co)
        report["fields"].append(fine[1]["bore_sha256"])
        report["fixed_currents_AB"] = study.endpoint(x,y).tolist()
        x,y = normalize(study.base.z_mm,nominal[0],fine[0],x,y)
        y = study.conjugate(x,y)
        report["normalized"] = verify(study,x,y,co)
        x,y,report["second"] = tune(study,x,y,10,energy_weight=.20,field_weight=.43,c50=2.2,
                                    prior=5.,max_move=.20,second=True)
    report["refit"] = verify(study,x,y,co)
    with args.output.open("x",encoding="utf8") as output:
        json.dump(report,output,indent=2,allow_nan=False)
        output.write("\n")
    print(report["refit"]["axial"],report["refit"]["field"])


if __name__=="__main__":
    main()
