"""Independent mesh and chromatic checks for the Normal B imaging corrector."""
from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import json

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.special import i0, betainc

from temsim.fem import post_objective as trim, projector as pj, projector_calibration as ca
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.paths import project_root
from temsim.physics.fei_tip_transport import REST_EV
if __package__:
    from .image_band_fit import load_basis, study_for, initial, ImagingFit
    from .image_corrector_fit import rays
    from .image_joint_audit import coefficients
    from .image_chromatic_audit import average, energy_measure
    from .image_band_report import magnetic
else:
    from image_band_fit import load_basis, study_for, initial, ImagingFit
    from image_corrector_fit import rays
    from image_joint_audit import coefficients
    from image_chromatic_audit import average, energy_measure
    from image_band_report import magnetic


def modal_basis(co,nr,nz):
    """Check the isolated OL bore separately with Q1 elements in r and z.

    Each cosine is an exact discrete Neumann eigenvector in z. Eliminate
    those slices with the consistent mass matrix. At the lateral wall set
    its prescribed Bz. The transition on flux is applied after this check.
    This does not solve a winding or leakage problem for the OL trim.
    """
    h = trim.RADIUS_MM/nr
    r = np.arange(nr+1)*h
    k = np.arange(len(co))*np.pi/trim.LENGTH_MM
    dz = trim.LENGTH_MM/nz
    lam = 12.*np.sin(.5*k*dz)**2/(dz**2*(2.+np.cos(k*dz)))
    radial = np.zeros((len(r),len(k)))
    # Element stiffness integral r/h² and the three independent entries of the weighted mass.
    a = r[:-1]
    stiff = a/h+.5
    for j,L in enumerate(lam):
        lo = stiff+L*h*(a/3.+h/12.)
        hi = stiff+L*h*(a/3.+h/4.)
        off = -stiff+L*h*(a/6.+h/12.)
        mat = np.zeros((3,nr))
        mat[0,1:] = off[:-1]
        mat[1] = lo+np.r_[0.,hi[:-1]]
        mat[2,:-1] = off[:-1]
        wall = i0(k[j]*r[-1])
        b = np.zeros(nr)
        b[-1] = -off[-1]*wall
        radial[:-1,j] = solve_banded((1,1),mat,b)
        radial[-1,j] = wall
    return r,k,radial


def modal_check(co,nr,nz):
    r,k,radial = modal_basis(co,nr,nz)
    z = np.linspace(0.,trim.LENGTH_MM,1001)
    window = betainc(6,6,np.clip(np.minimum(z,trim.LENGTH_MM-z)/trim.TRANSITION_MM,0.,1.))
    angles = np.cos(np.outer(z,k))
    probe = np.r_[0.,.05,.1,.25,1.,2.,trim.RADIUS_MM]
    bz = (angles*co) @ CubicSpline(r,radial)(probe).T
    exact = trim.modes(z,probe)@co
    diff = bz*window[:,None]-exact
    return dict(radial_elements=nr,axial_elements=nz,axis_peak_error_T=float(abs(diff[:,0]).max()),
                sampled_peak_error_T=float(abs(diff).max()),sampled_radii_mm=probe.tolist())


def fe_check(study,x,y,coefficients,nr,energies,mass):
    """Trace the same insert with a numerical radial field in the post-specimen OL.

    The angularly invariant OL subproblem is independent under the hard-edge
    condition. Substitute the finite element solution in the bore at constant
    wall excitation. Re-establish the image only with the projector drives.
    """
    base = study.base
    local = base.z_mm-base.z_mm[0]
    active = local<trim.LENGTH_MM
    z = local[active]
    radii = np.minimum(base.radii_mm,trim.RADIUS_MM)
    r,k,radial = modal_basis(coefficients,nr,nr*4)
    w = betainc(6,6,np.clip(np.minimum(z,trim.LENGTH_MM-z)/trim.TRANSITION_MM,0.,1.))
    estimated = (np.cos(np.outer(z,k))*coefficients)@CubicSpline(r,radial)(radii).T
    difference = estimated*w[:,None]-trim.modes(z,radii)@coefficients
    bore = base.bz_t_per_a_r.copy()
    bore[active,:,0] += difference/study.ol
    # Scratch copy for this transfer calculation only. Never export the
    # original field hash as the identity of the perturbed optical column.
    trial = replace(base,bz_t_per_a_r=bore,bz_t_per_a=bore[:,0,:].copy())
    test = ImagingFit(trial,study.geometry,study.ol,study.phase,study.joint,x,y,energy=study.energy)
    before = test.endpoint(x,y)
    tr,sol = test.build(x,y,check=True)
    cal = sol.report()
    phi = np.arange(12)*np.pi/6.
    errors = rays(tr,cal,np.sin(.03),phi,energies[:,None])[0]
    mono = rays(tr,cal,np.sin(.03),phi,study.energy,np.array([0.,1.536,1.536j])[:,None])[0]
    return dict(radial_elements=nr,axial_elements=nr*4,peak_difference_T=float(abs(difference).max()),
                fixed_currents_AB=before.tolist(),calibrated_A=sol.currents_a,lab=pj.verify_projector(tr,sol),
                reference_pm=float(np.mean(abs(mono[0])**2)**.5*1000.),axis_pm=average(errors,mass),
                additional_pm=float(np.mean(abs(mono[1:]-mono[:1])**2)**.5*1000.))


def chromatic_terms(study,x,y):
    """Partial derivative of the rotating-frame transfer B with respect to each rigidity ratio."""
    energy = study.energy
    amps = np.r_[study.ol,x[:4],y]
    mats,deltas = [],[]
    for seg,v in zip(study.segments,amps,strict=True):
        def matrix(val):
            return np.array(ca._integrate(*seg,val*val,np.empty((0,4)))).reshape(2,2)
        mats.append(matrix(v))
        deltas.append((matrix(v*1.000001)-matrix(v*.999999))/2.e-6)
    factor = (energy+REST_EV)/(energy*(energy+2.*REST_EV))
    a = np.linalg.multi_dot(mats[::-1])[0,0]
    names = ("OL","TL11","TL12","TL21","TL22","ADL","DL","IL","P1","P2")
    signed = {}
    for i,(name,d) in enumerate(zip(names,deltas,strict=True)):
        b = np.linalg.multi_dot((mats[:i]+[d]+mats[i+1:])[::-1])[0,1]
        signed[name] = float(-b*factor/a*np.sin(.03)*1.e9)
    return dict(contributions_pm_per_eV=signed,total_pm_per_eV=sum(signed.values()),
                abs_Cc_mm=float(abs(sum(signed.values()))*energy*1.e-9/np.sin(.03)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path)
    parser.add_argument("fields",type=Path)
    parser.add_argument("output",type=Path,help="Contains mesh-fit.json")
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report,landings = pj.trial_trace(args.illumination,profile)
    energies,mass = energy_measure(landings)
    root = project_root()/"configs/physics"
    config = root/"normal_projector_chromatic.json"
    select = lambda cfg: next(v for v in load_profile(cfg)["branches"] if v["mode"]=="imaging")
    entry,prior = select(config),select(root/"normal_projector_band.json")
    mesh = json.loads((args.output/"mesh-fit.json").read_bytes())
    bases = [load_basis(args.fields/(name+".npz"),entry["hp2_rad"],auxiliary=True) for name in ("nominal","refined")]
    if mesh["fields"] != [info["bore_sha256"] for _,info in bases]:
        raise ValueError("Independent mesh data do not match")
    ol = pj.objective_current(profile,report)
    co = entry["post_axis_T"]
    if ol != load_profile(config)["objective_A"] or co != mesh["refit"]["setting"]["post_axis_T"]:
        raise ValueError("Objective excitation changed")
    out = dict(landings_sha256=report["landings_sha256"],fields=mesh["fields"],
               separate_OL_mode_check=[modal_check(co,n,4*n) for n in (72,144,288,576)],
               scope="Joint 3D insert on two meshes. Separate ideal downstream OL trim, radial modal "
                     "validation for prescribed bore harmonics. Cc derived from infinitesimal angular "
                     "transfer at fixed current, reported in the kinetic energy convention.")
    for name,basis,case in (("prior",bases[0],prior),("new",bases[0],entry),
                            ("refined",bases[1],mesh["refit"]["setting"])):
        x,y = initial(case)
        study = study_for(profile,ol,basis,x,y,case["reference_energy_eV"],coefficients=case.get("post_axis_T"))
        row = out[name] = chromatic_terms(study,x,y)
        if name=="new":
            row["independent_OL"] = [fe_check(study,x,y,co,n,energies,mass) for n in (576,2304)]
        if name=="refined":
            tr,sol = study.build(x,y,check=True)
            cal = sol.report()
            ang = np.arange(12)*np.pi/6.
            origin = np.array([0.,1.536,1.536j,-1.536,-1.536j])[:,None]
            field = rays(tr,cal,np.sin(.030),ang,energies[:,None,None],origin)[0]
            u = np.linspace(.001,.030,30)
            p = rays(tr,cal,u[:,None],np.arange(24)*np.pi/12,study.energy)[0]
            row.update(axis_pm=average(field[:,0],mass),total_pm=average(field[:,1:],mass),
                       additional_pm=average(field[:,1:]-field[:,:1],mass),
                       fits=coefficients(u,p),lab=pj.verify_projector(tr,sol))
            row["independent_OL"] = [fe_check(study,x,y,co,2304,energies,mass)]
        print(name,row["abs_Cc_mm"],row.get("axis_pm"),flush=True)
        del study
    for file in ("joint.json","joint.npz","joint.png","convergence.json"):
        if (args.output/file).exists():
            raise FileExistsError(file)
    magnetic(args.output,bases,entry,mesh,config)
    with (args.output/"convergence.json").open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
