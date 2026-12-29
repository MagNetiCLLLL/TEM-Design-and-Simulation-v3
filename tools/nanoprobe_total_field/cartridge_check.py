"""Cross-check the retuned finer mesh and independently measure reverse flux."""
from __future__ import annotations

from pathlib import Path
import argparse
import hashlib
import json

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem import image_cartridge as mc, projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.paths import project_root
if __package__:
    from .cartridge_fit import starting, installed, initial, ImagingFit, load, return_check
    from .image_band_report import magnetic
    from .image_chromatic_audit import energy_measure, average, rays, coefficients
else:
    from cartridge_fit import starting, installed, initial, ImagingFit, load, return_check
    from image_band_report import magnetic
    from image_chromatic_audit import energy_measure, average, rays, coefficients


def probes(basis, entry, energies, mass):
    base,_,ol,g,_=starting()
    x,y=initial(entry)
    field=mc.apply(base,ol,entry["cartridge_A"],basis[2])
    study=ImagingFit(field,g,ol,entry["hp2_rad"],basis[:2],x,y,energy=entry["reference_energy_eV"])
    tr,sol=study.build(x,y,check=True)
    cal=sol.report()
    az=np.arange(12)*np.pi/6
    sites=np.array([0.,1.536,1.536j,-1.536,-1.536j])[:,None]
    rays_nm=rays(tr,cal,np.sin(.03),az,energies[:,None,None],sites)[0]
    u=np.linspace(.001,.03,30)
    e=rays(tr,cal,u[:,None],np.arange(24)*np.pi/12,study.energy)[0]
    return dict(verification=pj.verify_projector(tr,sol),image_count=len(cal["intermediate_planes"]["images"]),
                axis_pm=average(rays_nm[:,0],mass),field_total_pm=average(rays_nm[:,1:],mass),
                additional_pm=average(rays_nm[:,1:]-rays_nm[:,:1],mass),fits=coefficients(u,e))


def reverse(basis,entry,ol):
    """Compare the actual mounted and unmounted OL responses before any transport cut."""
    local=basis[2]
    coeffs=entry["cartridge_A"]
    a=np.array([coeffs[k] for k in mc.COILS])
    d=entry["insert_A"]
    dp=d["DP"]*np.exp(6j*entry["dp_rad"])
    x=[d[k] for k in mc.ROUND]
    z=local["offset_mm"]
    upstream=z<=0.
    # Odd azimuthal harmonics vanish on axis. Keep the m=0 projection of
    # both dodecapole quadratures and all five transfer-lens return fields.
    relay=local["round_bz"][:,0]@x+local["dp_bz"][:,0]@[dp.real,dp.imag]
    passive=(local["main"]-local["bare"])[:,0]*ol
    winding=local["coils"][:,0]@a
    total=passive+winding+relay
    curves=dict(offset_mm=z,passive_T=passive,windings_T=winding,relay_T=relay,combined_T=total)
    def sample(b):
        return dict(at_sample_T=float(CubicSpline(z,b)(-.0000025)),
                    peak_upstream_T=float(abs(b[upstream]).max()),
                    rms_12mm_T=float(np.mean(b[upstream&(z>=-12.)]**2)**.5),
                    signed_integral_T_mm=float(np.trapezoid(b[upstream],z[upstream])))
    report={name:sample(v) for name,v in curves.items() if name.endswith("_T")}
    # Direct field cancellation and field-integral sensitivity need both
    # common gain and independent winding perturbations.
    gain=local["coils"][:,0]*a
    source=np.sum(gain**2,axis=1)**.5
    report["rms_at_1ppm_T"]=float(CubicSpline(z,source)(-.0000025)*1.e-6)
    report["peak_single_load_T"]=float(abs(gain[upstream]).max())
    report["peak_A"]=float(abs(a).max())
    report["peak_At"]=float(max(abs(v*mc.hardware()["packs"][k]["turns"]) for k,v in coeffs.items()))
    report["peak_in_bore_T"]=float(abs(total).max())
    report["field_at_window_edge_T"]=float(np.interp(37.,z,total))
    return report,curves


def sensitivity(base,ol,local,entry,relay):
    """Propagate the complete residual and independent winding errors through the incident OL."""
    a=np.array([entry["cartridge_A"][k] for k in mc.COILS])
    def trace(amps):
        return return_check(base,ol,local,amps,additional_T=relay)
    def shift(amps):
        return trace(amps)["relative_map"][0][1]*np.sin(.030)*1.e9
    error=np.diag(a*1.e-6)
    slopes=[.5*(shift(a+v)-shift(a-v)) for v in error]
    return dict(nominal=trace(a),independent_1ppm_rms_pm=float(np.linalg.norm(slopes)),
                common_1ppm_change_pm=.5*(shift(a*1.000001)-shift(a*.999999)),
                derivatives_pm_per_ppm=dict(zip(mc.COILS,slopes,strict=True)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("beam","nominal","fine","destination"):
        parser.add_argument(name,type=Path)
    args=parser.parse_args()
    limit_worker()
    folder=args.destination
    for name in ("convergence.json","reverse.npz","joint.png","joint.json","joint.npz"):
        if (folder/name).exists():
            raise FileExistsError(name)
    src,landings=pj.trial_trace(args.beam,load_profile(default_fem_profile()))
    if src["sample"]<=2000000:
        raise ValueError("More than two million specimen arrivals required")
    energy,mass=energy_measure(landings)
    m=json.loads((folder/"mesh-fit.json").read_bytes())
    nominal,fine=load(args.nominal),load(args.fine)
    cfg=installed()
    entry=cfg["branches"][0]
    if (m["fields"]!=[u[1]["bore_sha256"] for u in (nominal,fine)]
            or m["cartridge_fields"]!=[u[1]["local_sha256"] for u in (nominal,fine)]
            or m["nominal"]["cartridge_A"]!=entry["cartridge_A"]):
        raise ValueError("Fields or installed cartridge changed")
    report=dict(schema="cartridge-validation-v1",landings_sha256=src["landings_sha256"],
                energy_eV=energy.tolist(),mass=mass.tolist(),fields=m["fields"],
                scope="On-axis increments with all 57 winding loads and passive iron, before "
                      "transport windows. Leakage from -140 mm to the specimen. RMS over the last "
                      "12 mm. Independent 1 ppm current jitter uses linear root sum of squares.")
    samples={}
    base,_,ol,_,_=starting()
    for key,basis,setting in (("nominal",nominal,entry),("fixed",fine,entry),
                               ("refit",fine,m["refit"]["setting"]),("diffraction",nominal,cfg["branches"][1]),
                               ("screen",nominal,cfg["branches"][2])):
        data,series=reverse(basis,setting,cfg["objective_A"])
        data["incident_map"]=sensitivity(base,ol,basis[2],setting,series["relay_T"])
        report[key]=data
        samples.update({key+"_"+k:v for k,v in series.items()})
    report["refit"]["probes"]=probes(fine,m["refit"]["setting"],energy,mass)
    config=project_root()/"configs/physics/normal_projector_cartridge.json"
    magnetic(folder,[nominal[:2],fine[:2]],entry,m,config)
    np.savez_compressed(folder/"reverse.npz",**samples)
    report["reverse_sha256"]=hashlib.sha256((folder/"reverse.npz").read_bytes()).hexdigest()
    with (folder/"convergence.json").open("x",encoding="utf8") as out:
        json.dump(report,out,indent=2,allow_nan=False)
        out.write("\n")
    print(report["refit"]["probes"]["axis_pm"],report["nominal"]["combined_T"])


if __name__=="__main__":
    main()
