"""Measure complete tip-to-specimen energy sensitivity, retaining all physical stops."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import restrict_aperture
from temsim.fem.large_angle import c1_insert
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.physics.fei_tip_transport import REST_EV, transport
from temsim.physics.joint_fem_column import column_inputs, trace_column

if __package__:
    from .gun_exit_cache import _digest
    from .population_trace import GUN_STEP_SCALE, _budgets
    from .relay_fit import stratified_indices
    from .sampling_study import prepare_launches
else:
    from gun_exit_cache import _digest
    from population_trace import GUN_STEP_SCALE, _budgets
    from relay_fit import stratified_indices
    from sampling_study import prepare_launches


def perturb(phase, offsets, radius_m):
    """Change total kinetic energy through normal momentum at fixed local tangential momentum."""
    normal = phase[:, :3]/radius_m + [0., 0., 1.]
    normal_u = np.sum(normal*phase[:, 3:], axis=1)
    if not np.allclose(np.linalg.norm(normal, axis=1), 1., atol=1.e-9, rtol=0.) or np.any(normal_u <= 0.):
        raise ValueError("Expected outward emission from the specified spherical cap")
    gamma = np.sqrt(1.+np.sum(phase[:, 3:]**2, axis=1))
    d = np.asarray(offsets)[:, None]/REST_EV
    square = normal_u**2 + d*(2.*gamma+d)
    keep = np.min(square, axis=0) > 0.
    new_u = np.sqrt(np.maximum(square[:, keep], 0.))
    launches = np.tile(phase[keep], (len(d), 1, 1))
    launches[:, :, 3:] += (new_u-normal_u[keep])[:, :, None]*normal[keep]
    return launches.reshape(-1, 6), keep


def compare(previous, new_plan, *, samples=512, delta=.04, gun_step=GUN_STEP_SCALE):
    if not 0. < delta < .1:
        raise ValueError("Specify a small positive energy step in eV")
    if not 0. < gun_step <= GUN_STEP_SCALE:
        raise ValueError("Use the normal gun step or a finer step")
    profile = load_profile(default_fem_profile())
    trace, old = trial_trace(previous, profile)
    plan = trace["illumination"]
    updated = load_profile(new_plan)
    if (plan["c1_diameter_um"] != updated["c1_diameter_um"]
            or updated["threefold_correction"]["baseline_field_sha256"] != plan["field_sha256"]):
        raise ValueError("Require two configurations with a common source and first stop")
    selected = stratified_indices(old["current_uA"], samples)
    ids = old["ray_ids"][selected]
    request = load_profile(input_file(profile, "electrodes"))["request"]
    c1, = [r for r in request["rings"] if r["key"] == "C1_aperture"]
    c2, = [r for r in request["rings"] if r["key"] == "condenser_aperture_2"]
    radius = request["cathode_geometry"]["apex_radius_nm"]*1.e-9
    offsets = np.array([-delta, -.5*delta, .5*delta, delta])
    budgets = _budgets(plan["count"])
    if len(budgets) != 1:
        raise ValueError("This diagnostic needs a single net")
    states = {}

    def solve(phase, weights, electric, magnetic, stops, exit_m):
        if not np.array_equal(weights[ids], old["current_uA"][selected]):
            raise ValueError("Launch weights have changed")
        block, allowed = perturb(phase[ids], offsets, radius)
        revised, _ = c1_insert(stops, c1, plan["c1_diameter_um"])
        identity = trace["fixed_current_validation"]["c1_stop"]
        if (_digest(phase, weights) != identity["source_launches_sha256"]
                or _digest(revised) != identity["stops_sha256"]):
            raise ValueError("Gun emission or stop geometry changed")
        if not len(block):
            raise ValueError("No physical normal momenta at all energy steps")
        events, exits, _ = transport(block, electric, magnetic, revised, np.empty(0), 0,
                                     gun_step, gun_exit_m=exit_m)
        states.update(allowed=ids[allowed], events=events, exits=exits)
        return events, exits, None

    mesh, *_ = prepare_launches(profile, budgets, 1, plan["seed"], gun_trace=solve)
    events = states["events"]
    live = events == -1
    keep = live.reshape(4, -1).all(axis=0)
    derivatives = []
    for trial in (plan, updated):
        field, aperture = trial_fields(profile, trial)
        grid = dict(mesh, radius=mesh["radius"].copy())
        restrict_aperture(grid, c2, aperture)
        initial, energy, *fields = column_inputs(grid, field, states["exits"][live])
        z = grid["z"]
        end, loss, _ = trace_column(initial, energy, z, grid["radius"], np.array([0, len(z)-1]), *fields)
        if np.any(loss < -1):
            raise ValueError("A perturbed trajectory left the field")
        ok = live.copy()
        ok[live] = loss == -1
        keep &= ok.reshape(4, -1).all(axis=0)
        xy = np.full((len(live), 2), np.nan)
        xy[live] = end[:, :2]*1.e9
        a, b, c, d = xy.reshape(4, -1, 2)
        derivatives.append(((d-a)/(2.*delta), (c-b)/delta))
    if keep.sum() < .9*samples:
        raise ValueError("Insufficient common support for the perturbation")

    def summary(coarse, fine):
        def rms(v):
            return float(np.sqrt(np.mean(np.sum(v[keep]**2, axis=1))))
        return dict(rms_nm_per_eV=rms(fine), coarse_nm_per_eV=rms(coarse),
                    step_change_rms_nm_per_eV=rms(fine-coarse))

    return dict(schema="large-angle-normal-emission-derivative-v1", seed=plan["seed"], launches=plan["count"],
                gun_step_scale=gun_step,
                old_field=plan["field_sha256"], new_field=updated["field_sha256"], strata=samples,
                physical_normal_energy=len(keep), common_strata=int(keep.sum()),
                distinct_common_ids=len(np.unique(states["allowed"][keep])),
                coarse_delta_eV=delta, fine_delta_eV=delta/2.,
                before=summary(*derivatives[0]), after=summary(*derivatives[1]),
                scope="Current-stratified previous arrivals. Tip position and local tangential momentum fixed. "
                      "Both the electrostatic gun and magnetic column retraced for all four energies.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-step", type=float, default=GUN_STEP_SCALE)
    parser.add_argument("--delta", type=float, default=.04)
    args = parser.parse_args()
    limit_worker()
    result = compare(args.previous, args.proposal, gun_step=args.gun_step, delta=args.delta)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(result)


if __name__ == "__main__":
    main()
