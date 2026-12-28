"""Restore the Normal B diffraction alignment from approximate branch seeds.

The detector length is fixed by the paraxial transfer. The two remaining
degrees of freedom bring the finite-angle pencil back to the ideal point
in both detector coordinates. Use the actual nonlinear laboratory trace,
including the measured rotation and the physical aperture stops.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import root

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, input_file, load_profile, validate_active_fem_profile
from temsim.fem.projector import (ProjectorTransport, objective_current, projector_field,
                                  projector_geometry, trial_trace, verify_projector)
from temsim.fem.projector_calibration import _nodes, _path, validate_setting
from temsim.fem.resources import limit_worker

# Local seeds from a signed current sweep on the installed four round lenses.
# DL and P2 reverse polarity for the angular rotation condition.
START = {"camera": [-7.268, 6.163, 9.721, -2.494],
         "flu_screen": [-7.250, 6.624, 9.833, -.724]}
LENGTH = 50.
# Centre the fit between the canonical 0.030 test and a literal 30 mrad ray.
TILT = .5*(.030+np.sin(.030))


def residual(a, b, rotation, hit):
    """Two first-order constraints and two nonlinear displacements."""
    rotated = complex(*hit)*np.exp(-1j*rotation)
    error = rotated/(TILT*b)-1.
    return np.array([a/1000., abs(b)/LENGTH-1., error.real*1000., error.imag*1000.])


def fit(profile, report, detector, start, *, trimmed=False):
    geometry = projector_geometry(profile, detector)
    field = projector_field(profile, geometry.detector_z_mm)
    energy = load_profile(input_file(profile, "electrodes"))["request"]["high_tension_v"]
    ol = objective_current(profile, report)
    if trimmed:
        from temsim.fem.post_objective import apply_trim
        field = apply_trim(field, ol)
    nodes = _nodes(field, geometry, energy)

    def evaluate(x):
        amps = np.r_[ol, x]
        path, rotation, _ = _path(nodes, amps)
        tracer = ProjectorTransport(field, geometry, dict(zip(field.names, amps, strict=True)))
        ray = tracer.trace([[0., 0., TILT, 0.]], energy, canonical=True, keep=0)
        if not ray.hit[0]:
            raise ValueError("The finite-angle pencil was intercepted")
        return residual(*path[-1, :2], rotation[-1], ray.final_mm[0])

    trial = root(evaluate, start, options=dict(xtol=1.e-11, maxfev=65))
    if not np.isfinite(trial.fun).all() or np.linalg.norm(trial.fun) > 1.e-6:
        raise ValueError(f"Diffraction fit failed ({trial.message})")
    setting = validate_setting(field, geometry, "diffraction", LENGTH, energy, np.r_[ol, trial.x], nodes)
    tracer = ProjectorTransport(field, geometry, setting.currents_a)
    check = verify_projector(tracer, setting)
    return dict(initial_A=start, calibration=setting.report(), lab_validation=check,
                residual=trial.fun.tolist(), evaluations=trial.nfev)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    report, _ = trial_trace(args.illumination, profile)
    if not normal_default.matches_relay(report, profile) or report["illumination"]["geometry"] != "split_return":
        raise ValueError("Use a fresh Normal B launch")
    results = dict(schema="normal-b-diffraction-fit-v1", field_sha256=report["field_sha256"],
                   target_length_mm=LENGTH, fit_momentum=float(TILT))
    for detector, start in START.items():
        results[detector] = fit(profile, report, detector, start)
        print(detector, results[detector]["calibration"]["currents_a"], flush=True)
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(results, fp, indent=2, allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
