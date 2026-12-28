"""Refine a physical coil FEM candidate at fixed condenser excitation and current.

A shape step optimizes all seven auxiliary ampere-turns, the series
objective current and the 14 relay drives. A wave step keeps the seven
annuli fixed and uses the adjoint image merit for the other drives.
Only a separate trace on independent launches can validate a candidate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import read_lenses, restrict_aperture
from temsim.fem.large_angle_wave import reconstruct
from temsim.fem.objective_coil import SCHEMA, apply_coils, read_basis, response, specification
from temsim.fem.objective_grid import refine_mesh
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.fem.threefold import ThreefoldMerit
from temsim.fem.window_study import WindowStudy
from temsim.paths import bundled_root

if __package__:
    from .cc_measure import _paraxial
    from .flux_fit import _refine, _settings, _with_pencils
    from .higher_order_fit import OL, SCALES, _relay
    from .large_angle_aperture import incident
    from .objective_fit import _shape_step
else:
    from cc_measure import _paraxial
    from flux_fit import _refine, _settings, _with_pencils
    from higher_order_fit import OL, SCALES, _relay
    from large_angle_aperture import incident
    from objective_fit import _shape_step


ROOT = bundled_root() / "docs/nanoprobe/data"
DRIVES = len(SCALES)


def reference_plan(study, old, substeps):
    """Retain every prior excitation and change only objective RK resolution."""
    from temsim.fem.objective_field import apply_target
    spec = dict(old["objective_field"], rk_substeps=substeps)
    trial = apply_target(study, study.compose(old["current_A"]), spec)
    return dict(old, objective_field=spec, field_sha256=str(trial["field_sha"]))


def candidate(study, old, vector, substeps):
    """Freeze a signed candidate on the original gun and condenser system."""
    settings = _settings(old["current_A"], vector[:DRIVES])
    spec = specification(vector[OL], vector[DRIVES:], substeps=substeps)
    trial = apply_coils(study, settings, spec)
    baseline = reference_plan(study, old, substeps)
    correction = dict(schema="large-angle-coils-v1", preserve_current=True,
                      baseline_field_sha256=baseline["field_sha256"], training_count=16384,
                      training_seed=8107, target_alpha95_mrad=35., target_column_waists=5,
                      method="Joint downstream and auxiliary current optimization with fixed C1, C2 and stops.",
                      model="Isolated axisymmetric linear P2 objective on the installed iron. "
                            "Seven finite annular auxiliaries and two series main packs. "
                            "No wall target, saturation, thermal limits or energy filtering.")
    return dict(old, count=16384, seed=8107, lenses_A=read_lenses(settings), current_A=settings,
                field_sha256=str(trial["field_sha"]), objective_field=spec, cc_correction=correction)


def fit(profile, cache, start_file, settings_file, shape_step=None, angle=35.):
    old = load_profile(ROOT / "large_angle_objective/proposal.json")
    cfg = load_profile(settings_file)
    start_plan = load_profile(start_file)
    spec = start_plan["objective_field"]
    amp = start_plan["current_A"]
    if (spec.get("schema") != SCHEMA or start_plan["mode"] != old["mode"]
            or any(start_plan[k] != old[k] for k in ("c1_diameter_um", "foil_diameter_um"))
            or any(start_plan["lenses_A"][k] != old["lenses_A"][k] for k in ("C1", "C2"))
            or amp.keys() != old["current_A"].keys() or start_plan["geometry"] != "installed"):
        raise ValueError("Use the matched coil FEM branch with the original condenser drives and apertures")
    trial, diameter = trial_fields(profile, start_plan)
    mesh, table, rays, _ = incident(profile, cache, 16384, 8107, old["c1_diameter_um"])
    mesh = refine_mesh(mesh, spec)
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, diameter)
    study = WindowStudy(profile, table)
    augmented, shape = _with_pencils(rays, mesh["z"][0])
    modes = () if shape_step is None else np.eye(7)
    trace, initial, factors, current, _, energies = _relay(
        mesh, table, study, trial, augmented, amp, objective_modes=modes)
    n = len(current)-int(np.prod(shape[:-1]))
    if n <= 0 or np.any(current[n:] != 0.) or np.any(current[:n] <= 0.):
        raise ValueError("Separated probes must have zero current")
    probes = np.arange(n, len(current))
    initial, factors, current, energies = [x[:n] for x in (initial, factors, current, energies)]
    start = np.r_[[next(v for k, v in amp.items() if k.partition("/")[0] == name)
                   for name in SCALES], np.zeros(len(modes))]
    responses = read_basis()

    def complete(x):
        rings = np.asarray(spec["coil_at"])
        return np.r_[x[:DRIVES], rings+x[DRIVES:] if len(modes) else rings]

    def cc(x):
        return _paraxial(trace(x, probes).reshape(shape), .25)["cc_mm"]

    def axial(x):
        spectrum = responses @ np.r_[x[OL], complete(x)[DRIVES:]]
        return float(response([mesh["z"][-1]*1.e3], [0.], spectrum)[1][0, 0])

    weights = (3., 1.6) if len(modes) else (cfg["threefold_weight"], cfg["energy_weight"])
    merit = ThreefoldMerit(initial, energies, current, threefold_weight=weights[0], energy_weight=weights[1])
    if len(modes):
        x = _shape_step(trace, cc, start, initial, factors, current, merit, shape_step, angle, coils=True)
    else:
        x, _, _ = _refine(trace, cc, start, initial, factors, current, energies, axial(start), merit, cfg)
    plan = candidate(study, old, complete(x), spec["rk_substeps"])

    def measure(vector):
        end = trace(vector, np.arange(n))
        data = dict(entrance=initial, energy_eV=energies, current_uA=current, end=end, axial_field_T=axial(vector))
        wave, _ = reconstruct(data)
        return dict(cc_mm=cc(vector), geometric=merit.measure(end), wave={k: wave[k] for k in (
            "d50_nm", "d95_nm", "alpha95_mrad", "third_harmonic_fraction", "phase_residual_rms_nm",
            "outside_05_fraction", "outside_10_fraction", "sample_pA", "warnings")})

    return plan, dict(schema="objective-coil-fit-v1", baseline=start_plan["field_sha256"],
                      field=plan["field_sha256"], training_count=16384, arrivals=n,
                      shape_step_mm=shape_step, before=measure(start), after=measure(x))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--start", type=Path, default=ROOT / "large_angle_coil/start.json")
    parser.add_argument("--settings", type=Path, default=ROOT / "large_angle_coil/checkpoint.json")
    parser.add_argument("--shape-step", type=float, help="Desired paraxial Cc reduction in mm")
    parser.add_argument("--angle", type=float, default=35.)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a fresh output path")
    limit_worker()
    plan, audit = fit(load_profile(default_fem_profile()), args.gun_cache, args.start, args.settings,
                      args.shape_step, args.angle)
    args.output.mkdir(parents=True)
    for name, data in (("proposal", plan), ("training", audit)):
        (args.output / (name+".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",
                                                  encoding="utf8")
    print(audit)


if __name__ == "__main__":
    main()
