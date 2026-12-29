"""Trim the joint image relay at one fixed reference energy for the entire beam."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import image_column as ic, projector as pj
from temsim.fem.resources import limit_worker
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.paths import project_root
if __package__:
    from .image_joint_fit import ImagingFit, load_basis, normalize, vector
    from .image_joint_audit import statistics
    from .image_corrector_fit import rays
else:
    from image_joint_fit import ImagingFit, load_basis, normalize, vector
    from image_joint_audit import statistics
    from image_corrector_fit import rays


def initial(entry):
    x,y = vector(entry)
    for key in ic.AUX:
        value = entry["insert_A"].get(key,0.)*np.exp(3j*entry.get("trim_rad",{}).get(key,0.))
        x = np.r_[x,value.real,value.imag]
    return x,y


def setting(x,y,phase,energy):
    drives = dict(zip(ic.ROUND,np.r_[x[:4],y[0]],strict=True))
    drives.update(HP1=x[4],HP2=x[5])
    angles = {}
    for i,key in enumerate(("DP",*ic.AUX)):
        amp = complex(*x[6+2*i:8+2*i])
        drives[key] = abs(amp)
        angles[key] = float(np.angle(amp)/(6 if key=="DP" else 3))
    return dict(mode="imaging",detector="camera",target=100000,insert_A=drives,hp2_rad=phase,
                drives_A=dict(zip(("DL","IL","P1","P2"),y[1:],strict=True)),
                dp_rad=angles.pop("DP"),trim_rad=angles,reference_energy_eV=float(energy))


def refine(study,x,y,steps=8,*,spread=.30,field_weight=.70,prior=1.0,wide=False):
    """Damped Gauss-Newton search with correction of the five stiffest combinations.

    The optimisation uses five azimuths in one threefold sector. Angular
    validation uses a full circle. Dispersion is measured by a fixed 0.2 eV
    energy difference, with a weight from the measured incident spread.
    """
    if wide:
        scale = np.array([.18,.21,.11,.11,1.5,.4,28.,28.,.21,.21,.6,.6])
    else:
        scale = np.array([.06,.10,.06,.06,.7,.2,10.,10.,.08,.08,.3,.3])
    n = 5
    phi = np.arange(n)*np.pi*2/(3*n)
    u = np.sin([.015,.023,.030,.035,.030,.030,.030])[:,None]
    sites = np.array([0.,0.,0.,0.,0.,1.,1j])[:,None]*1.536
    energy = np.full(len(u),study.energy,dtype=float)
    energy[4] += .20
    weight = ([.12,.27,1.,.10] if wide else [.25,.46,1.45,.24])+[spread/.20,field_weight,field_weight]

    def residual(d):
        a = x+scale*d
        b = study.conjugate(a,y)
        e = 1000.*study.trial(a,b,u,phi,energy[:,None],sites)
        e[4:] -= e[2]
        e *= np.array(weight)[:,None]/np.sqrt(n)
        return np.r_[e.ravel().view(float),d*prior]

    d = np.zeros(len(x))
    history = []
    for _ in range(steps):
        step = 1.e-6
        f = residual(d)
        jac = np.column_stack([(residual(d+delta)-f)/step for delta in np.eye(len(x))*step])
        left,values,right = np.linalg.svd(jac,full_matrices=False)
        shift = -right.T@((left.T@f)/values)
        history.append(float(np.linalg.norm(f)))
        delta = shift/max(1.,np.linalg.norm(shift)/(.95 if wide else .38))
        for alpha in (1.,.4,.15,.04):
            trial = d+delta*alpha
            try:
                g = residual(trial)
                for _ in range(4):
                    correction = -right[:5].T@((left[:,:5].T@g)/values[:5])
                    if np.linalg.norm(correction)<2.e-7:
                        break
                    trial += correction
                    g = residual(trial)
            except ValueError:
                # A large trial can lose the imaging conjugate or clip a pencil.
                continue
            if np.linalg.norm(g)<history[-1]:
                break
        else:
            break
        d = trial
    a = x+scale*d
    return a,study.conjugate(a,y),history


def evaluate(study,x,y):
    tr,sol = study.build(x,y,check=True)
    cal = sol.report()
    phi = np.arange(72)*np.pi/36
    origin = np.r_[0.,1.536,-1.536,1.536j,-1.536j][:,None]
    err = rays(tr,cal,np.sin(.030),phi,study.energy,origin)[0]
    chrom = rays(tr,cal,np.sin(.030),phi,study.energy+.2)[0]
    return dict(setting=setting(x,y,study.phase,study.energy),calibration=cal,lab=pj.verify_projector(tr,sol),
                axial=statistics(err[0]),field=statistics(err[1:]-err[0]),dispersion_0p2_eV=statistics(chrom-err[0]))


def study_for(profile,ol,fields,x,y,energy,*,coefficients=None):
    geometry = ic.geometry(profile,"camera",shield=True,auxiliary=True)
    base = ic.blank(profile,geometry,ol,coefficients=coefficients)
    return ImagingFit(base,geometry,ol,fields[1]["hp2_rad"],fields,x,y,energy=energy)


def optimize_nominal(profile,ol,fields,entry,mean):
    """Continue from the previous joint insert and restore the leading ring harmonics."""
    base,y0 = initial(entry)
    history = {}
    wide = study_for(profile,ol,fields,base,y0,300000.47)
    x,_,history["wide"] = refine(wide,base,wide.conjugate(base,y0),steps=2,
                                  spread=.36,field_weight=.75,prior=.28,wide=True)
    del wide
    local = study_for(profile,ol,fields,base,y0,300000.52)
    y = local.conjugate(x,local.conjugate(base,y0))
    x,y,history["local"] = refine(local,x,y,steps=15,spread=.308,field_weight=.70,prior=.65)
    del local
    study = study_for(profile,ol,fields,x,y,mean)
    y = study.conjugate(x,y)
    phi = np.arange(7)*2.*np.pi/21.
    steps = np.array([1.e-7,1.e-6,1.e-6,.1,.1])

    def error(delta):
        trial = x.copy()
        trial[3:8] += delta
        solution = study.conjugate(trial,y)
        e = study.trial(trial,solution,np.sin(.030),phi)*1000.
        h = np.fft.fft(e)/len(phi)
        return np.r_[h[0].real,h[-1].real,h[-1].imag,h[-2].real,h[-2].imag]

    for _ in range(2):
        residual = error(np.zeros(5))
        jac = np.column_stack([(error(delta)-residual)/step for delta,step in
                               zip(np.diag(steps),steps,strict=True)])
        x[3:8] -= np.linalg.solve(jac,residual)
        y = study.conjugate(x,y)
    return dict(result=evaluate(study,x,y),cost=history)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path)
    parser.add_argument("fields",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--from-prior",action="store_true",
                        help="Repeat the nominal design search from the older joint insert instead of remeshing.")
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report,landings = pj.trial_trace(args.illumination,profile)
    ol = pj.objective_current(profile,report)
    config = load_profile(project_root()/"configs/physics/normal_projector_band.json")
    if ol != config["objective_A"]:
        raise ValueError("Unexpected objective setting")
    entry = next(item for item in config["branches"] if item["mode"]=="imaging")
    energy = entry["reference_energy_eV"]
    weights = landings["current_uA"]
    mean = np.average(landings["energy_eV"],weights=weights)
    spread = np.sqrt(np.average((landings["energy_eV"]-mean)**2,weights=weights))
    nominal = load_basis(args.fields/"nominal.npz",entry["hp2_rad"],auxiliary=True)
    if args.from_prior:
        prior = load_profile(project_root()/"configs/physics/normal_projector_joint.json")
        original = next(item for item in prior["branches"] if item["mode"]=="imaging")
        if original["hp2_rad"] != entry["hp2_rad"] or prior["objective_A"] != ol:
            raise ValueError("Prior geometry or objective mismatch")
        data = optimize_nominal(profile,ol,nominal,original,mean)
        data.update(schema="image-band-search-v1",landings_sha256=report["landings_sha256"],
                    bore_sha256=nominal[1]["bore_sha256"])
        with args.output.open("x",encoding="utf8") as output:
            json.dump(data,output,indent=2,allow_nan=False)
            output.write("\n")
        print(data["result"]["axial"],data["result"]["field"])
        return
    fine = load_basis(args.fields/"refined.npz",entry["hp2_rad"],auxiliary=True)
    if fine[1]["unknowns"] <= nominal[1]["unknowns"]:
        raise ValueError("A denser validation mesh is required")
    x,y = initial(entry)
    study = study_for(profile,ol,fine,x,y,energy)
    data = dict(schema="image-band-remesh-v1",landings_sha256=report["landings_sha256"],
                fields=[b[1]["bore_sha256"] for b in (nominal,fine)],
                source_mean_eV=mean,source_sd_eV=spread,fixed_currents_AB=study.endpoint(x,y).tolist())
    x,y = normalize(study.base.z_mm,nominal[0],fine[0],x,y)
    y = study.conjugate(x,y)
    data["normalized"] = evaluate(study,x,y)
    print("Normalized", data["normalized"]["axial"],flush=True)
    x,y,data["cost"] = refine(study,x,y,steps=12,spread=spread,prior=4.)
    data["refit"] = evaluate(study,x,y)
    print("Fine",data["refit"]["axial"],data["refit"]["field"],flush=True)
    with args.output.open("x",encoding="utf8") as output:
        json.dump(data,output,indent=2,allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
