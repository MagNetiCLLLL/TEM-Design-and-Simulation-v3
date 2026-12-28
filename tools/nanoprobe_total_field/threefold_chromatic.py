"""Check chromatic sensitivity at fixed gun-exit positions and directions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import restrict_aperture
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.physics.joint_fem_column import column_inputs, trace_column

if __package__:
    from .large_angle_aperture import incident
    from .relay_fit import stratified_indices
else:
    from large_angle_aperture import incident
    from relay_fit import stratified_indices


def _slope(profile, mesh, exits, plan, delta):
    field, aperture = trial_fields(profile, plan)
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    grid = dict(mesh, radius=mesh["radius"].copy())
    restrict_aperture(grid, foil, aperture)
    initial, energy, *fields = column_inputs(grid, field, exits)
    z = grid["z"]
    # Centered differences at two scales without changing either launch slope.
    offsets = np.array([-delta, -.5*delta, .5*delta, delta])
    rays = np.tile(initial, (4, 1))
    energies = (energy[None, :]+offsets[:, None]).ravel()
    end, loss, _ = trace_column(rays, energies, z, grid["radius"], np.array([0, len(z)-1]), *fields)
    if np.any(loss < -1):
        raise ValueError("A perturbed trajectory left the solved field")
    both = (loss.reshape(4, -1) == -1).all(axis=0)
    xy = end[:, :2].reshape(4, -1, 2)*1.e9
    return both, (xy[3]-xy[0])/(2.*delta), (xy[2]-xy[1])/delta


def compare(previous, new_plan, cache, *, samples=512, delta=.25):
    if not 0 < delta < 5. or not np.isfinite(delta):
        raise ValueError("Specify a positive small energy increment in eV")
    profile = load_profile(default_fem_profile())
    trace, old = trial_trace(previous, profile)
    plan = trace["illumination"]
    updated = load_profile(new_plan)
    if (plan["c1_diameter_um"] != updated["c1_diameter_um"]
            or updated["threefold_correction"]["baseline_field_sha256"] != plan["field_sha256"]):
        raise ValueError("The two fits must share a gun and the same first aperture")
    mesh, _, rays, _ = incident(profile, cache, plan["count"], plan["seed"], plan["c1_diameter_um"])
    exits, ids, weights, _ = rays
    selected = stratified_indices(old["current_uA"], samples)
    launch = old["ray_ids"][selected]
    if not np.array_equal(weights[launch], old["current_uA"][selected]):
        raise ValueError("The reference source weights have changed")
    index = np.searchsorted(ids, launch)
    if not np.array_equal(ids[index], launch):
        raise ValueError("Reference rays no longer exit the gun")
    before, after = [_slope(profile, mesh, exits[index], trial, delta) for trial in (plan, updated)]
    keep = before[0] & after[0]
    if keep.sum() < .90*samples:
        raise ValueError("Insufficient common rays at both energy perturbations")

    def metrics(result):
        def rms(a):
            return float(np.sqrt(np.mean(np.sum(a[keep]**2, axis=1))))
        return dict(rms_nm_per_eV=rms(result[2]), coarse_nm_per_eV=rms(result[1]),
                    step_change_rms_nm_per_eV=rms(result[1]-result[2]))

    return dict(schema="large-angle-energy-derivative-v1", seed=plan["seed"], launches=plan["count"],
                old_field=plan["field_sha256"], new_field=updated["field_sha256"],
                strata=samples, common_strata=int(keep.sum()), distinct_common_ids=len(np.unique(launch[keep])),
                coarse_delta_eV=delta, fine_delta_eV=.5*delta, before=metrics(before), after=metrics(after),
                scope="Current-stratified previous arrivals. Compare the common transmitted subset only. "
                      "The gun-exit positions and slopes are fixed. This measures the downstream column "
                      "derivative, separately from the energy regression of the full emission.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("proposal", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", required=True, type=Path)
    args = parser.parse_args()
    limit_worker()
    result = compare(args.previous, args.proposal, args.gun_cache)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")
    print(result)


if __name__ == "__main__":
    main()
