"""Paired physical image correctors with the same incident beam and current distribution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
if __package__:
    from .image_corrector_fit import rays
    from .projector_cs_audit import energy_quadrature
else:
    from image_corrector_fit import rays
    from projector_cs_audit import energy_quadrature


def statistics(e):
    return dict(rms_pm=float(np.sqrt(np.mean(abs(e)**2))*1000), peak_pm=float(abs(e).max()*1000))


def coefficients(u, polar):
    """Project out the signed mean and the negative sixth harmonic before the radial fit."""
    spectrum = np.fft.fft(polar)/polar.shape[1]
    radial = spectrum[:,0].real
    six = spectrum[:,-6]
    estimates = {}
    for stop in (7,9,11):
        powers = np.arange(1,stop+1,2)
        basis = (u[:,None]/.03)**powers
        c = np.linalg.lstsq(basis,radial,rcond=None)[0]
        # The regular hexad starts at fifth order.
        a = np.linalg.lstsq(basis[:,2:],six,rcond=None)[0]
        estimates[str(stop)] = dict(C30_mm=float(c[1]*1.e-6/.03**3),
                                    C50_mm=float(c[2]*1.e-6/.03**5),
                                    abs_C56_mm=float(abs(a[0])*1.e-6/.03**5),
                                    fit_rms_pm=float(np.mean((radial-basis@c)**2)**.5*1000))
    return estimates


def measure(tr,cal,energy=None):
    phi = np.arange(144)*np.pi/72.
    single = cal["energy_ev"]
    e, _ = rays(tr,cal,np.sin(.030),phi,single)
    h = np.fft.fft(e)/len(e)
    u = np.linspace(.001,.030,30)
    cone, _ = rays(tr,cal,u[:,None],phi[::6],single)
    row = dict(ring=statistics(e), magnitude_pm=(abs(e)*1000).tolist(),
               polar_pm={str(i):float(abs(h[i])*1000) for i in (-6,-3,0,3,6)},
               six_rms_pm=float(1000*np.hypot(abs(h[-6]),abs(h[6]))),
               fits=coefficients(u,cone), canonical_mrad=(1000*u).tolist(),
               rms_pm=(np.mean(abs(cone)**2,axis=1)**.5*1000).tolist(),
               peak_pm=(abs(cone).max(1)*1000).tolist())
    if energy is not None:
        centres,mass = energy
        measured,_ = rays(tr,cal,np.sin(.030),phi[::6],centres[:,None])
        row["energy_64_rms_pm"] = float(np.sqrt(mass @ np.mean(abs(measured)**2,axis=1))*1000.)
        # Subtract the on-axis aberration before testing the finite image field.
        origins = np.array([0.,1.536,10.,50.])[:,None,None]*np.exp(1j*np.arange(8)[:,None]*np.pi/4)
        delta,_ = rays(tr,cal,np.sin(.030),phi[::6],single,origins)
        row["field_nm"] = {str(d):statistics(q-delta[0]) for d,q in zip(abs(origins[:,0,0]),delta,strict=True)}
    print(row["ring"],row["fits"]["9"],row.get("energy_64_rms_pm"),flush=True)
    return row


def audit(profile,report,energy):
    out = {}
    for k in ("original","joint"):
        tr, record = pj.solve_projector(profile,report,"imaging","camera",original_insert=k=="original",prior_joint=k=="joint")
        cal = record["calibration"]
        if (tr.cs_index != -1 or len(cal["intermediate_planes"]["images"])!=4
                or (k=="joint") != bool(cal["image_corrector"].get("joint_sha256"))):
            raise ValueError("Unexpected physical calibration")
        out[k] = dict(measure(tr,cal,energy),calibration=cal,lab=record["validation"])
    tr.hexes[tr.hexes[:,0]==3.,3:] = 0.
    out["dp_off"] = measure(tr,cal)
    tr.hexes[:,3:] = 0.
    out["all_multipoles_off"] = measure(tr,cal)
    del tr
    tr, record = pj.solve_projector(profile,report,"imaging","camera",step_mm=.025,prior_joint=True)
    out["half_step"] = measure(tr,record["calibration"])
    for detector in ("camera","flu_screen"):
        tr, record = pj.solve_projector(profile,report,"diffraction",detector,prior_joint=True)
        cal = record["calibration"]
        al = np.arange(1.,101.)
        e,_ = rays(tr,cal,np.sin(.001*al),0.,cal["energy_ev"])
        out[detector] = dict(calibration=cal,lab=record["validation"],mrad=al.tolist(),
                             position_error_um=abs(e).tolist(),at_30_um=float(abs(e[29])),
                             max_through_30_um=float(max(abs(e[:30]))))
    return out


def plot(data,path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12,7),layout="constrained")
    axes = fig.subplots(2,2).ravel()
    fig.suptitle("Normal B   /   Image-side correction at 300 keV",weight="bold",fontsize=16)
    for k,c,title in (("original","#596583","Original pair"),("dp_off","#b36918","New relay, trim off"),
                      ("joint","#007470","New relay, trim on")):
        row = data[k]
        axes[0].semilogy(row["canonical_mrad"],row["rms_pm"],lw=2,color=c,label=title)
        values=row["magnitude_pm"]
        axes[1].semilogy(np.linspace(0,360,len(values)+1),values+values[:1],color=c,lw=1.7)
        x=np.arange(3)+dict(original=-.26,dp_off=0.,joint=.26)[k]
        axes[2].bar(x,[row["polar_pm"][i] for i in ("0","3","-6")],width=.25,color=c)
    axes[0].set(title="Object RMS through the cone",xlabel="Normalized transverse momentum × 1000",ylabel="pm")
    axes[0].legend(frameon=False)
    axes[1].set(title="Object error at 30 mrad",xlabel="Azimuth (degrees)",ylabel="pm",xlim=(0,360))
    axes[2].set(title="Complex polar displacement at 30 mrad",xticks=[0,1,2],
                xticklabels=["Mean","+3","−6"],yscale="log",ylabel="Magnitude (pm)")
    for label,k,c in (("Camera","camera","#007470"),("Screen","flu_screen","#596583")):
        row=data[k]
        axes[3].plot(row["mrad"][:30],row["position_error_um"][:30],color=c,label=label,lw=2)
    axes[3].set(title="50 mm diffraction calibration",xlabel="Specimen angle (mrad)",ylabel="Detector error (µm)")
    axes[3].legend(frameon=False)
    for a in axes:
        a.grid(alpha=.2)
    fig.savefig(path,dpi=145)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path)
    parser.add_argument("out",type=Path)
    args=parser.parse_args()
    limit_worker()
    profile=load_profile(default_fem_profile())
    report,arrivals=pj.trial_trace(args.illumination,profile)
    energy=energy_quadrature(arrivals,64)
    data=dict(schema="joint-image-audit-v1",field_sha256=report["field_sha256"],
              incident_landings_sha256=report["landings_sha256"],sample=report["sample"],
              sample_pA=report["sample_nA"]*1000.,energy_ev=energy[0].tolist(),mass=energy[1].tolist(),
              azimuth_deg=(np.arange(144)*2.5).tolist())
    data.update(audit(profile,report,energy))
    args.out.mkdir(exist_ok=True,parents=True)
    with (args.out/"correction.json").open("x",encoding="utf8") as f:
        json.dump(data,f,indent=2,allow_nan=False)
        f.write("\n")
    plot(data,args.out/"correction.png")


if __name__=="__main__":
    main()
