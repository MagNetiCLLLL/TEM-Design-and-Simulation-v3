"""Scale the seven ring currents together at constant paraxial focus.

Use only the series objective current to follow the local focus branch.
The other drives stay fixed. This diagnostic does not enforce the final
cone angle or waive the full population tests for an operating point.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem import objective_coil as coil
from temsim.fem.illumination import restrict_aperture
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fem_inner_batch import trace_batch
from temsim.physics.joint_fem_column import column_inputs

if __package__:
    from .cc_measure import _paraxial
    from .flux_fit import _with_pencils
    from .large_angle_aperture import incident
    from .objective_coil_checks import segment
else:
    from cc_measure import _paraxial
    from flux_fit import _with_pencils
    from large_angle_aperture import incident
    from objective_coil_checks import segment


def continuation(evaluate, current, steps):
    """Follow the stationary waist in small steps and monitor the local slope."""
    if type(steps) is not int or steps < 1:
        raise ValueError("Use a positive number of continuation steps")
    first = evaluate(current, 1.)
    target = first["paraxial_focus_offset_nm"]
    rows = []
    slope = None
    for fraction in np.linspace(1., 0., steps+1):
        trial = evaluate(current, fraction) if rows else first
        for _ in range(10):
            error = trial["paraxial_focus_offset_nm"] - target
            if abs(error) < 1.e-4:
                break
            if slope is None or abs(slope) < 1.:
                raise ValueError("Degenerate focus branch")
            correction = np.clip(-error/slope, -2., 2.)
            current += correction
            trial = evaluate(current, fraction)
            delta = trial["paraxial_focus_offset_nm"] - target
            slope = (delta-error)/correction
        else:
            raise ValueError("Focus continuation failed. Increase the number of steps")
        slope = (evaluate(current+1.e-5, fraction)["paraxial_focus_offset_nm"]
                 - trial["paraxial_focus_offset_nm"])/1.e-5
        if rows and (rows[-1]["focus_nm_per_A"]*slope <= 0. or abs(current-rows[-1]["series_A"]) > 2.):
            raise ValueError("Possible change of focus branch. Increase the number of steps")
        row = dict(ring_fraction=float(fraction), series_A=float(current), focus_nm_per_A=float(slope),
                   small_pencil_mrad=trial["pencils"][-1]["rms_angle_mrad"],
                   **{k: v for k, v in trial.items() if k != "pencils"})
        rows.append(row)
        print(f"{fraction:.3f}  {current:.6f} A  {trial['cc_mm']:.7f} mm", flush=True)
    return rows


def sweep(cache, steps, count=65536, seed=19271):
    profile = load_profile(default_fem_profile())
    plan = load_profile(coil.BASIS.with_name("proposal.json"))
    spec = plan["objective_field"]
    mesh, _, rays, _ = incident(profile, cache, count, seed, plan["c1_diameter_um"])
    foil, = [f for f in load_profile(input_file(profile, "electrodes"))["request"]["rings"]
             if f["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, plan["foil_diameter_um"])
    table, _ = trial_fields(profile, plan)
    split = int(np.searchsorted(mesh["z"], 1.575))
    augmented, shape = _with_pencils(rays, mesh["z"][0])
    pencils = augmented[0][len(rays[0]):]
    initial, energy, b, r, ep, r2, factor, polar = column_inputs(mesh, table, pencils)
    state, loss, _ = trace_batch(initial, energy, mesh["z"][:split+1], mesh["radius"][:split],
                                 np.array([split]), b[:2*split+1], r, ep[:2*split+1], r2, factor, polar,
                                 None, inner_coefficients(b[:2*split+1]))
    if np.any(loss != -1):
        raise ValueError("The condenser intercepted a paraxial pencil")
    del b
    z, stops, field, r, ep, r2, factor, polar = segment(mesh, split, spec["rk_substeps"], table)
    nodes = np.sort(np.r_[z, .5*(z[:-1]+z[1:])])
    j = np.searchsorted(nodes, .001*coil.START_MM)
    basis = coil.read_basis()
    args = nodes[j:], r, field.shape[2]
    series = coil.component(*args, basis[:, 0])
    rings = coil.component(*args, basis[:, 1:] @ spec["coil_at"])
    reference = field[j:].copy()
    inner = inner_coefficients(field)
    obs = np.array([len(stops)])

    def evaluate(current, scale):
        field[j:] = reference + series*(current-spec["main_A"]) + rings*(scale-1.)
        inner[j:] = inner_coefficients(field[j:])
        end, loss, _ = trace_batch(state, energy, z, stops, obs, field, r, ep, r2, factor,
                                    polar, None, inner, vector=True)
        if np.any(loss != -1):
            raise ValueError("The objective intercepted a paraxial pencil")
        return _paraxial(end.reshape(shape), .25)

    return dict(schema="objective-coil-sweep-v1", count=count, seed=seed, field_sha256=plan["field_sha256"],
                pencil_radius_um=.125, energy_eV=300000., focus_tolerance_nm=1.e-4,
                scope="Only the seven auxiliary excitations and the main series current change. "
                      "Cone angle and waist topology are unconstrained in this paraxial diagnostic.",
                rows=continuation(evaluate, spec["main_A"], steps))


def minimum_plan(report):
    """Freeze the lowest sampled Cc for a separate, full, off-axis replay."""
    from temsim.fem.illumination import read_lenses
    from temsim.fem.lens_scan_fields import load_bore_table
    from temsim.fem.window_study import WindowStudy

    profile = load_profile(default_fem_profile())
    plan = load_profile(coil.BASIS.with_name("proposal.json"))
    if (report["schema"] != "objective-coil-sweep-v1"
            or report["field_sha256"] != plan["field_sha256"]):
        raise ValueError("Sweep and objective proposal do not match")
    row = min(report["rows"], key=lambda point: point["cc_mm"])
    currents = {key: row["series_A"] if key.startswith("objective_lens/") else value
                for key, value in plan["current_A"].items()}
    ref = plan["objective_field"]
    spec = coil.specification(row["series_A"], row["ring_fraction"]*np.array(ref["coil_at"]),
                              substeps=ref["rk_substeps"])
    study = WindowStudy(profile, load_bore_table(profile, "column"))
    field = coil.apply_coils(study, currents, spec)
    correction = dict(plan["cc_correction"], method="Minimum paraxial Cc along the fixed-focus ring sweep.",
                      training_count=report["count"], training_seed=report["seed"])
    return dict(plan, field_sha256=str(field["field_sha"]), current_A=currents, lenses_A=read_lenses(currents),
                objective_field=spec, cc_correction=correction, count=report["count"], seed=report["seed"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--gun-cache", type=Path)
    source.add_argument("--pick-minimum", type=Path, help="Write a replay proposal from a completed sweep")
    parser.add_argument("--steps", type=int, default=64)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report file")
    limit_worker()
    result = (minimum_plan(load_profile(args.pick_minimum)) if args.pick_minimum
              else sweep(args.gun_cache, args.steps))
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
