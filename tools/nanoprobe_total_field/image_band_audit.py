"""Compare three fixed image settings on one measured specimen energy distribution."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import image_column as ic, projector as pj, projector_calibration as ca
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
if __package__:
    from .image_corrector_fit import rays
    from .image_joint_audit import coefficients, statistics
    from .projector_cs_audit import energy_quadrature
else:
    from image_corrector_fit import rays
    from image_joint_audit import coefficients, statistics
    from projector_cs_audit import energy_quadrature


def average(errors,mass):
    power = np.mean(abs(errors.reshape(len(mass),-1))**2,axis=1)
    return float(np.sqrt(power@mass)*1000.)


def measure(tr,cal,landings):
    """Full-circle pencils plus field dependence relative to the matching on-axis ray."""
    phi = np.arange(144)*np.pi/72
    u = np.sin(.030)
    centre = cal["energy_ev"]
    mono = rays(tr,cal,u,phi,centre)[0]
    spectrum = np.fft.fft(mono)/len(phi)
    voltage = rays(tr,cal,u,phi[::4],300000.)[0]
    energies,mass = energy_quadrature(landings,128)
    band = rays(tr,cal,u,phi[::6],energies[:,None])[0]
    row = dict(reference_30=statistics(mono),at_300keV=statistics(voltage),
               energy_eV=energies.tolist(),mass=mass.tolist(),rms_128_pm=average(band,mass),
               rms_by_energy_pm=(np.mean(abs(band)**2,axis=1)**.5*1000.).tolist(),
               harmonics_pm={str(k):float(abs(spectrum[k])*1000.) for k in (-6,-3,0,3,6)})
    # Use the same grouped actual energies at every sampled angle and site.
    coarse,prob = energy_quadrature(landings,12)
    angles = np.array([5.,10.,15.,20.,23.,25.,27.,28.,29.,30.,31.,33.,35.,36.])
    axis,_ = rays(tr,cal,np.sin(.001*angles[:,None,None]),phi[::12],coarse[:,None])
    row["sweep_mrad"] = angles.tolist()
    row["sweep_pm"] = [average(q,prob) for q in axis]
    phi_field = np.arange(8)[:,None]*np.pi/4
    radii = np.array([0.,.068,.768,1.536,10.,50.])
    sites = radii[:,None,None]*np.exp(1j*phi_field)
    mapped = rays(tr,cal,u,phi[::6],centre,sites)[0]
    row["field_nm"] = {str(r):statistics(q-mapped[0]) for r,q in zip(radii,mapped,strict=True)}
    offsets = np.r_[0.,1.536*np.exp(1j*np.arange(4)*np.pi/2)]
    field = rays(tr,cal,u,phi[::12],coarse[:,None,None],offsets[:,None])[0]
    row["field_12"] = dict(centre_pm=average(field[:,0],prob),total_pm=average(field[:,1:],prob),
                            additional_pm=average(field[:,1:]-field[:,:1],prob))
    momentum = np.linspace(.001,.030,30)
    polar = rays(tr,cal,momentum[:,None],phi[::6],centre)[0]
    row["fits"] = coefficients(momentum,polar)
    side = rays(tr,cal,u,phi[::6],centre+np.array([-.1,.1])[:,None])[0]
    row["energy_slope_pm_per_eV"] = statistics((side[1]-side[0])/.2)["rms_pm"]
    return row


def field_band(tr,cal,landings):
    """Independently trace both the dumbbell radius and the wider field across the energy band."""
    energy,mass = energy_quadrature(landings,128)
    angle = np.arange(12)*np.pi/6.
    radii = np.array([.068,1.536])
    sites = np.r_[0.,(radii[:,None]*np.array([1.,1j,-1.,-1j])).ravel()]
    # Bound memory while keeping the same rays for all three calibrations.
    samples = []
    for group in np.array_split(energy,8):
        e = rays(tr,cal,np.sin(.03),angle,group[:,None,None],sites[:,None])[0]
        samples.append(e)
    field = np.concatenate(samples,axis=0)
    row = dict(centre_pm=average(field[:,0],mass),lab_energy_eV=cal["energy_ev"])
    for k,r in enumerate(radii):
        outer = field[:,1+4*k:5+4*k]
        row[str(r)] = dict(total_pm=average(outer,mass),additional_pm=average(outer-field[:,:1],mass))
    return row


def refocused(profile,report,energy):
    """Fresh original insert. Change only the downstream focus and magnification drives."""
    ol = pj.objective_current(profile,report)
    _,entry = pj._normal_settings(profile,report,"imaging","camera",1.e5,ol,300000.,prior_joint=True)
    geometry = ic.geometry(profile,"camera",shield=True)
    field,insert = ic.assemble(profile,geometry,ol,entry)
    sol = ca.calibrate(field,geometry,"imaging",objective_a=ol,energy_ev=energy,drives=entry["drives_A"])
    tr = pj.ProjectorTransport(field,geometry,sol.currents_a,subdivide=2)
    cal = sol.report()
    cal["image_corrector"] = insert
    return tr,dict(calibration=cal,validation=pj.verify_projector(tr,sol))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--field-only",action="store_true",
                        help="Run the denser 128-group off-axis comparison as a separate check")
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report,landings = pj.trial_trace(args.illumination,profile)
    e,w = landings["energy_eV"],landings["current_uA"]
    mean = np.average(e,weights=w)
    out = dict(schema="normal-band-audit-v1",field_sha256=report["field_sha256"],
               incident_landings_sha256=report["landings_sha256"],sample=report["sample"],
               specimen_pA=report["sample_nA"]*1000.,mean_eV=mean,
               sd_eV=np.sqrt(np.average((e-mean)**2,weights=w)),
               scope="All angles use sin(alpha) and positive-current energy quadrature. "
                     "One set of drives per case. 128 groups x 24 azimuths at 30 mrad. "
                     "Field test with 12 groups, 12 azimuths and four sites at 1.536 nm.")
    if args.field_only:
        out.update(schema="normal-band-sites-v1",
                   scope="30 mrad, 128 current-weighted energy groups, 12 azimuths, "
                         "centre and four cardinal directions at 0.068 and 1.536 nm.")
    for key in ("band","prior","focus"):
        if key=="focus":
            tr,rec = refocused(profile,report,out["band"]["calibration"]["energy_ev"])
        else:
            tr,rec = pj.solve_projector(profile,report,"imaging","camera",prior_joint=key=="prior",prior_band=key=="band")
        cal = rec["calibration"]
        if tr.cs_index != -1 or len(cal["intermediate_planes"]["images"])!=4:
            raise ValueError("Wrong insert or number of real images")
        row = field_band(tr,cal,landings) if args.field_only else measure(tr,cal,landings)
        print(key,row if args.field_only else (row["rms_128_pm"],row["field_12"]),flush=True)
        out[key] = dict(row,calibration=cal,lab=rec["validation"])
        del tr
    if args.field_only:
        with args.output.open("x",encoding="utf8") as f:
            json.dump(out,f,indent=2,allow_nan=False)
            f.write("\n")
        return
    tr,rec = pj.solve_projector(profile,report,"imaging","camera",step_mm=.025,prior_band=True)
    centre = rec["calibration"]["energy_ev"]
    phi = np.arange(72)*np.pi/36
    err = rays(tr,rec["calibration"],np.sin(.030),phi,centre,np.array([0.,1.536,1.536j])[:,None])[0]
    out["half_step"] = dict(centre=statistics(err[0]),field=statistics(err[1:]-err[0]),lab=rec["validation"])
    with args.output.open("x",encoding="utf8") as f:
        json.dump(out,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
