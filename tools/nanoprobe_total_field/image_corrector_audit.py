"""Check physical Normal B correction against an unpowered pair and the historical equivalent."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker

if __package__:
    from .image_corrector_fit import distribution, fit, rays
    from .projector_cs_audit import energy_quadrature
else:
    from image_corrector_fit import distribution, fit, rays
    from projector_cs_audit import energy_quadrature


U = np.sin(.030)
AZ = np.arange(144)*2*np.pi/144


def stats(e):
    return dict(rms=float(np.sqrt(np.mean(abs(e)**2))), peak=float(np.max(abs(e))))


def ring(tr, cal):
    return stats(rays(tr, cal, U, AZ, cal["energy_ev"])[0])


def angular(tr, cal, energies, mass, distributed):
    angle = AZ if distributed else AZ[:1]
    energy = cal["energy_ev"]
    data = dict(validation_30_nm=ring(tr, cal))
    e, traced = rays(tr, cal, U, angle, energy, keep=len(angle))
    if distributed:
        for key in ("HP1", "HP2"):
            i = abs(traced.z_mm-cal["image_corrector"]["z_mm"][key]) <= 20.
            data[key+"_max_radius_mm"] = float(np.linalg.norm(traced.xy_mm[:, i], axis=-1).max())
    spectrum = np.fft.fft(e)/len(angle)
    data.update(azimuth_deg=np.degrees(angle).tolist(), magnitude_nm=abs(e).tolist(),
                polar_harmonics_nm={str(i):float(abs(spectrum[i])) for i in (-6,-3,0,3,6)}
                if distributed else {})
    alpha = np.arange(1.,37.)
    e, _ = rays(tr, cal, np.sin(alpha[:, None]*.001), angle[::4], energy)
    data.update(tilt_mrad=alpha.tolist(), peak_nm=abs(e).max(1).tolist(),
                rms_nm=np.sqrt(np.mean(abs(e)**2, axis=1)).tolist())
    e, _ = rays(tr, cal, U, angle[::6], energies[:,None])
    data["energy_30_rms_nm"] = float(np.sqrt(mass @ np.mean(abs(e)**2,axis=1)))
    data["energy_azimuth_count"] = e.shape[1]
    print(cal["branch"], data["validation_30_nm"], data["energy_30_rms_nm"], flush=True)
    return data


def imaging(profile, report, rays_at_sample):
    energies, mass = energy_quadrature(rays_at_sample, 64)
    data = dict(energy_ev=energies.tolist(), relative_weights=mass.tolist())
    old, receipt = pj.solve_projector(profile, report, "imaging", "camera", equivalent=True)
    data["equivalent"] = angular(old, receipt["calibration"], energies, mass, False)
    del old
    tr, receipt = pj.solve_projector(profile, report, "imaging", "camera", original_insert=True)
    cal = receipt["calibration"]
    if cal["branch"] != "normal-b-projection-v3" or tr.cs_index >= 0 or "cs_corrector" in cal:
        raise ValueError("Expected the physical insert alone")
    data.update(calibration=cal, laboratory=receipt["validation"])
    data["powered"] = angular(tr, cal, energies, mass, True)
    energy = cal["energy_ev"]
    points = np.array([0.,1.536,10.,50.])[:,None,None]*np.exp(1j*np.arange(8)[:,None]*np.pi/4)
    e, _ = rays(tr, cal, U, AZ[::6], energy, points)
    data["field_30_nm"] = {str(k):dict(total=stats(v), change=stats(v-e[0]))
                           for k,v in zip(abs(points[:,0,0]),e,strict=True)}
    spec = cal["image_corrector"]
    x = [spec["currents_a"]["HP1"],spec["currents_a"]["HP2"],spec["rotation_rad"]["HP2"]]
    apply = distribution(tr, cal)
    data["sensitivity"] = []
    for delta in ([.0001,0,0], [0,.0001,0], [.001,.001,0], [0,0,.0001]):
        apply([x[0]*(1+delta[0]), x[1]*(1+delta[1]), x[2]+delta[2]])
        data["sensitivity"].append(dict(dHP1=delta[0], dHP2=delta[1], dtheta_rad=delta[2],
                                        nm=ring(tr,cal)))
    apply([0.,0.,x[2]])
    data["unpowered"] = angular(tr, cal, energies, mass, False)
    for scale in (1., 1.5):
        distribution(tr, cal, scale)(x)
        check = dict(frozen_nm=ring(tr,cal), fit=fit(tr,cal,scale=scale), refitted_nm=ring(tr,cal))
        data["hex_scale_"+str(scale)] = check
        print(scale, check, flush=True)
    del tr
    tr, r = pj.solve_projector(profile, report, "imaging", "camera", step_mm=.025, original_insert=True)
    data["half_step_nm"] = ring(tr,r["calibration"])
    return data


def diffraction(profile, report, detector):
    tr, receipt = pj.solve_projector(profile,report,"diffraction",detector,original_insert=True)
    cal = receipt["calibration"]
    alphas = np.arange(1.,101.)
    e, _ = rays(tr,cal,np.sin(alphas*.001),0.,cal["energy_ev"])
    return dict(calibration=cal,laboratory=receipt["validation"],tilt_mrad=alphas.tolist(),
                error_um=abs(e).tolist(),physical_30_um=abs(e[29]),
                max_through_30_um=float(max(abs(e[:30]))))


def plot(results, path):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(12,7),layout="constrained")
    ax = fig.subplots(2,2).ravel()
    fig.suptitle("Normal B   /   Image corrector at 300 kV", fontsize=17,weight="bold")
    image = results["imaging"]
    for tag,label,color in (("unpowered","Hexapoles off","#bc6b13"),("powered","3D FEM","#007472"),
                            ("equivalent","Previous equivalent","#566983")):
        data = image[tag]
        ax[0].semilogy(data["tilt_mrad"],data["rms_nm"],lw=2,color=color,label=label)
    ax[0].set(xlabel="Specimen angle (mrad)", ylabel="Object RMS error (nm)")
    ax[0].set_title("Angular sweep",loc="left")
    ax[0].legend(frameon=False)
    m = image["powered"]
    t = np.r_[m["azimuth_deg"],360.]
    v = 1000*np.r_[m["magnitude_nm"],m["magnitude_nm"][0]]
    ax[1].plot(t,v,lw=2,color="#007472")
    ax[1].set(xlabel="Azimuth (degrees)",ylabel="Object error (pm)",xlim=(0,360),ylim=(0,None))
    ax[1].set_title("All azimuths at 30 mrad",loc="left")
    for i,key in enumerate(("camera","flu_screen")):
        data=results[key]
        for a,n in zip(ax[2:],(30,100)):
            a.plot(data["tilt_mrad"][:n],data["error_um"][:n],lw=2,
                   label=("Camera","Screen")[i],color=("#007472","#566983")[i])
    for a,limit in zip(ax[2:],(30,100)):
        a.set_title(f"Diffraction through {limit} mrad",loc="left")
        a.set(xlabel="Specimen angle (mrad)",ylabel="Detector error (µm)")
        a.legend(frameon=False)
    for a in ax:
        a.grid(alpha=.2)
    fig.savefig(path,dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report, arrivals = pj.trial_trace(args.illumination,profile)
    result = dict(schema="image-corrector-audit-v1",field_sha256=report["field_sha256"],
                  incident_landings_sha256=report["landings_sha256"], sample=report["sample"],
                  sample_pA=report["sample_nA"]*1000.)
    result["imaging"] = imaging(profile,report,arrivals)
    for key in ("camera","flu_screen"):
        result[key] = diffraction(profile,report,key)
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/"correction.json").open("x",encoding="utf8") as fp:
        json.dump(result,fp,indent=2,allow_nan=False)
        fp.write("\n")
    plot(result,args.output/"correction.png")


if __name__ == "__main__":
    main()
