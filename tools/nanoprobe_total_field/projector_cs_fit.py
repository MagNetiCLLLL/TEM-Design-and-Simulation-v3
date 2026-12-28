"""Fit the Normal B projection after the OL trim, without a detector-side correction.

Use the existing imaging relay as a seed. Hold all paraxial controls fixed
while fitting cubic, quintic and septic radial kicks in the post-OL drift.
Use separate diffraction solves on that same trimmed magnetic field.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import normal_default, projector as pj, projector_calibration as ca
from temsim.fem.post_objective import apply_trim
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.resources import limit_worker
from temsim.paths import project_root

if __package__:
    from .projector_diffraction_fit import fit as diffraction
else:
    from projector_diffraction_fit import fit as diffraction


def train(field, geometry, sol):
    """Linearize with B(z) to update a fixed, rotational, thin corrector.

    The object-to-map matrix has top row (A_z, B_z). With B_final=0
    its inverse implies a detector response of -M B_z to a small kick.
    Trace the whole column on each iteration to account for nonlinearities.
    """
    spec = dict(z_mm=1615., energy_ev=sol.energy_ev, strengths=[0., 0., 0.])
    tr = pj.ProjectorTransport(field, geometry, sol.currents_a, subdivide=2, corrector=spec)
    b = np.interp(spec["z_mm"], sol.z_mm, sol.b_mm)
    # Half-step offsets reserve all integer mrad angles for validation.
    tilt = (np.arange(36)+.5)*.001
    states = np.zeros((len(tilt), 4))
    states[:, 2] = tilt
    amps = np.zeros(3)
    steps = []
    for j in range(5):
        tr.set_corrector(spec["energy_ev"], amps)
        ray = tr.trace(states, spec["energy_ev"], canonical=True, keep=len(tilt))
        if not np.all(ray.hit):
            raise ValueError("A training ray did not reach the active camera")
        plane = np.searchsorted(ray.z_mm, spec["z_mm"])
        rho = np.linalg.norm(ray.xy_mm[:, plane], axis=1)
        xy = ray.final_mm[:, 0]+1j*ray.final_mm[:, 1]
        error = xy*np.exp(-1j*sol.rotation_rad[-1])/sol.a[-1]
        basis = rho[:, None]**[3, 5, 7]
        steps.append(dict(strengths=amps.tolist(), max_mm=float(rho.max()),
                          largest_kick_urad=float(np.max(abs(basis @ amps))*1.e6),
                          rms_nm=float(np.sqrt(np.mean(abs(error)**2))*1.e6),
                          max_nm=float(np.max(abs(error))*1.e6)))
        if j < 4:
            amps += np.linalg.lstsq(b*basis, error.real, rcond=None)[0]
    spec["strengths"] = amps.tolist()
    return spec, dict(steps=steps, training_u=tilt.tolist(), response_mm=float(b),
                      paraxial=pj.verify_projector(tr, sol))


def fit_all(profile, report):
    source = load_profile(project_root()/"configs/physics/normal_projector.json")
    ol = pj.objective_current(profile, report)
    if ol != source["objective_A"] or not normal_default.matches_relay(report, profile):
        raise ValueError("Use the installed Normal B illumination")
    results = dict(field_sha256=report["field_sha256"])
    setup = dict(source, schema="normal-b-projection-v2", branches=[])
    for entry in source["branches"]:
        mode, detector = entry["mode"], entry["detector"]
        start = entry["drives_A"]
        if mode == "imaging":
            g = pj.projector_geometry(profile, detector)
            f = apply_trim(pj.projector_field(profile, g.detector_z_mm), ol)
            sol = ca.calibrate(f, g, mode, objective_a=ol, energy_ev=source["voltage_V"],
                               target=entry["target"], drives=start)
            if len(sol.intermediate_planes()["images"]) != 4:
                raise ValueError("Lost a real image")
            spec, trace = train(f, g, sol)
            setup["cs_corrector"] = spec
            trace["calibration"] = sol.report()
        else:
            seed = [start[n] for n in ("DL", "IL", "P1", "P2")]
            trace = diffraction(profile, report, detector, seed, trimmed=True)
        results[mode+"_"+detector] = trace
        current = trace["calibration"]["currents_a"]
        setup["branches"].append(dict(entry, drives_A={key: current[key] for key in start}))
        print(mode, detector, current, flush=True)
    return dict(schema="projection-cs-fit-v1", controls=setup, records=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    report, _ = pj.trial_trace(args.illumination, profile)
    data = fit_all(profile, report)
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(data, fp, indent=2, allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
