"""Evaluate the Normal B chromatic relay with the camera's measured energy groups."""
from __future__ import annotations

import argparse
from pathlib import Path
import json

import numpy as np

from temsim.fem import image_column as ic, projector as pj
from temsim.fem.diffraction import _groups
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.paths import project_root
if __package__:
    from .image_corrector_fit import rays
    from .image_joint_audit import coefficients, statistics
    from .image_band_audit import average
    from .projector_cs_audit import energy_quadrature
else:
    from image_corrector_fit import rays
    from image_joint_audit import coefficients, statistics
    from image_band_audit import average
    from projector_cs_audit import energy_quadrature


def energy_measure(landings):
    energy,weight = landings["energy_eV"],landings["current_uA"]
    tags = _groups(energy,weight,None,128,max_bins=128)
    if not np.array_equal(np.unique(tags),np.arange(128)):
        raise ValueError("All 128 energy bands must have arrivals")
    bins = [tags==i for i in range(128)]
    mean = np.array([(weight[q]/weight[q].sum()) @ energy[q] for q in bins])
    mass = np.array([weight[q].sum() for q in bins])
    return mean,mass/mass.sum()


def controlled(profile,report,entry):
    """Recalibrate only the downstream imager after substituting the new OL trim."""
    ol = pj.objective_current(profile,report)
    geometry = ic.geometry(profile,"camera",shield=True,auxiliary=True)
    field,spec = ic.assemble(profile,geometry,ol,entry)
    sol = pj.calibrate(field,geometry,"imaging",objective_a=ol,energy_ev=entry["reference_energy_eV"],
                       drives=entry["drives_A"])
    tr = pj.ProjectorTransport(field,geometry,sol.currents_a,subdivide=2)
    return tr,dict(calibration=dict(sol.report(),image_corrector=spec),validation=pj.verify_projector(tr,sol),
                   field=field.meta)


def check(tr,record,landings,energies,mass):
    cal = record["calibration"]
    if (tr.cs_index!=-1 or len(cal["intermediate_planes"]["images"])!=4
            or record["validation"]["status"]!="PASS" or not cal["image_corrector"]["joint_sha256"]):
        raise ValueError("Calibration or physical-insert check failed")
    centre = cal["energy_ev"]
    angle = np.arange(144)*np.pi/72
    u = np.sin(.030)
    ring = rays(tr,cal,u,angle,centre)[0]
    sector = angle[::6]
    p = np.linspace(.001,.030,30)
    polar = rays(tr,cal,p[:,None],sector,centre)[0]
    slope = rays(tr,cal,u,sector,centre+np.array([-.10,.10])[:,None])[0]
    slope = statistics((slope[1]-slope[0])/.20)["rms_pm"]
    harmonic = np.fft.fft(ring)/len(ring)
    # Retain the previous equal-population grouping for a separate like-for-like check.
    old,masses = energy_quadrature(landings,128)
    legacy = rays(tr,cal,u,sector,old[:,None])[0]
    sites = np.r_[0.,(np.array([.068,1.536])[:,None]*np.array([1.,1j,-1.,-1j])).ravel()]
    chunks = []
    for group in np.array_split(energies,8):
        chunks.append(rays(tr,cal,u,angle[::12],group[:,None,None],sites[:,None])[0])
    field = np.concatenate(chunks,axis=0)
    axis = field[:,0]
    means = axis.T @ mass
    result = dict(calibration=cal,lab=record["validation"],post_objective=record["field"]["post_objective"],
                  reference=statistics(ring),fits=coefficients(p,polar),slope_pm_per_eV=slope,
                  harmonics_pm={str(i):float(abs(harmonic[i])*1000.) for i in (-6,-3,0,3,6)},
                  equal_population_128_pm=average(legacy,masses),axis_pm=average(axis,mass),
                  energy_spread_only_pm=average(axis-means,mass),mean_vector_rms_pm=statistics(means)["rms_pm"],
                  energy_rms_pm=(np.mean(abs(axis)**2,axis=1)**.5*1000.).tolist())
    for index,key in enumerate(("0.068","1.536")):
        shifted = field[:,1+4*index:5+4*index]
        result[key] = dict(total_pm=average(shifted,mass),additional_pm=average(shifted-axis[:,None],mass))
    # Independent ring azimuths, small cone to high angles, with the same 128 groups.
    rings = np.array([10.,15.,20.,25.,27.,29.,30.,31.,33.,35.])
    e = rays(tr,cal,np.sin(.001*rings[:,None,None]),(np.arange(5)+.5)*2.*np.pi/15.,
             energies[:,None])[0]
    result.update(angles_mrad=rings.tolist(),angle_rms_pm=[average(a,mass) for a in e])
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--cartridge",action="store_true",help="Compare physical OL against the previous prescribed field")
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report,landings = pj.trial_trace(args.illumination,profile)
    e,w = landings["energy_eV"],landings["current_uA"]
    mean = np.average(e,weights=w)
    energies,mass = energy_measure(landings)
    out = dict(schema="normal-chromatic-audit-v1",field_sha256=report["field_sha256"],
               incident_landings_sha256=report["landings_sha256"],sample=report["sample"],
               specimen_pA=report["sample_nA"]*1000.,mean_eV=mean,sd_eV=np.sqrt(np.average((e-mean)**2,weights=w)),
               energy_eV=energies.tolist(),mass=mass.tolist(),grouped_sd_eV=np.sqrt(mass@(energies-mean)**2),
               scope="Same 128 current-quantile energy bins as TEM, 12 azimuths on axis and at four sites "
                     "per field radius. Equal-population comparison uses 24 azimuths. Additional field "
                     "displacement is relative to the corresponding on-axis pencil at fixed energy.")
    if args.cartridge:
        out.update(schema="normal-cartridge-audit-v1",emitted=report["emitted"])
    for key in (("new","prior") if args.cartridge else ("new","prior","shape_only")):
        if key=="shape_only":
            previous = load_profile(project_root()/"configs/physics/normal_projector_band.json")
            entry = next(v for v in previous["branches"] if v["mode"]=="imaging")
            tr,rec = controlled(profile,report,dict(entry,post_axis_T=out["new"]["post_objective"]["axis_coefficients_T"]))
        else:
            tr,rec = pj.solve_projector(profile,report,"imaging","camera",
                                        prior_band=not args.cartridge and key=="prior",
                                        prior_chromatic=(key=="prior" if args.cartridge else key=="new"))
        row = check(tr,rec,landings,energies,mass)
        print(key,row["axis_pm"],row["1.536"],row["fits"]["9"],flush=True)
        out[key] = row
        del tr
    tr,rec = pj.solve_projector(profile,report,"imaging","camera",step_mm=.025,prior_chromatic=not args.cartridge)
    cal = rec["calibration"]
    phi = np.arange(72)*np.pi/36
    err = rays(tr,cal,np.sin(.030),phi,cal["energy_ev"],np.array([0.,1.536,1.536j])[:,None])[0]
    band = rays(tr,cal,np.sin(.030),phi[::6],energies[:,None])[0]
    out["half_step"] = dict(centre=statistics(err[0]),field=statistics(err[1:]-err[0]),lab=rec["validation"],
                            axis_pm=average(band,mass))
    with args.output.open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
