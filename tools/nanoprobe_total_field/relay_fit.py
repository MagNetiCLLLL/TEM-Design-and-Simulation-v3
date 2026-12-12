"""Explore a downstream current adjustment without changing the selected FEM point.

Use a separate, independent sampling study and conjugacy check before keeping a trial.
The search weights and relative bounds below are numerical choices, not instrument limits.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from temsim.fem.relay import SCHEMA, reference, trial_currents, trial_table
from temsim.fem.resources import limit_worker
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.physics.fem_source_sampling import landing_metrics
from temsim.physics.bore_interpolation import column_samples, inner_coefficients
from temsim.physics.joint_fem_column import RoundFlux, _trace_column, column_inputs, trace_column

# (lens or winding, fractional search radius about the base current, finite difference step)
CONTROLS = (
    ("probe_tl12_lens", .01, 2e-7), ("mini_condenser", .01, 2e-7),
    ("objective_lens", .01, 2e-7), ("qpolx", 400., 1e-4), ("qpoly", 400., 1e-4),
    ("probe_hp1_hexapole", 4., 1e-4), ("probe_hp2_hexapole", 4., 1e-4),
    ("probe_hpol_hexapole_x", 4., 1e-4), ("probe_hpol_hexapole_y", 4., 1e-4),
    ("probe_hpc_hexapole_x", 4., 1e-4), ("probe_hpc_hexapole_y", 4., 1e-4),
)


def _potential(states, ep, r2):
    s = np.sum(states[:, :2]**2, axis=1)
    j = np.searchsorted(r2, s, side="right") - 1
    return ep[j, 0] + (s-r2[j])*ep[j, 1]


def stratified_indices(weight, count):
    """Midpoint quadrature of cumulative current for training only, retaining repeated strata."""
    weight = np.asarray(weight, float)
    if (type(count) is not int or count < 1 or weight.ndim != 1 or not weight.size
            or not np.isfinite(weight).all() or weight.min() <= 0):
        raise ValueError("Invalid training current or number of strata")
    cumulative = np.cumsum(weight)
    return np.searchsorted(cumulative, cumulative[-1]*((np.arange(count)+.5)/count))


def tune(profile, budget, seed, evaluations, start=None, angle_weight=12., *,
         strata=None, tail_weight=0., angle_scale=1.):
    if __package__:
        from .sampling_study import prepare_launches
    else:
        from sampling_study import prepare_launches

    if not (0. < angle_scale and np.isfinite(angle_scale) and 0. <= tail_weight and np.isfinite(tail_weight)):
        raise ValueError("Use a positive angle scale and nonnegative tail weight")
    currents = profile["current_A"]
    groups = [[k for k in currents if k.split("/")[0] == name] for name, _, _ in CONTROLS]
    if any(not group or any(not currents[k] for k in group) for group in groups):
        raise ValueError("Each control needs a non-zero independent winding basis")
    initial = trial_currents(profile, start) if start is not None else {}
    x0 = np.array([initial.get(k, currents[k])/currents[k]-1. for k, *_ in groups])
    bounds = np.array([limit for _, limit, _ in CONTROLS])
    steps = np.array([step for _, _, step in CONTROLS])
    if np.any(abs(x0) > bounds) or not np.isfinite(angle_weight) or angle_weight <= 0 or evaluations < 1:
        raise ValueError("Check the starting currents, angle weight and evaluation budget")

    def trial(x):
        return dict(schema=SCHEMA, reference=reference(profile),
                    current_A={k: float((1+v)*currents[k]) for v, group in zip(x, groups) for k in group})

    mesh, table, exits, entering, _, weights, parents, _ = prepare_launches(profile, [budget], 1, seed)
    z = mesh["z"]
    knots = table["z_m"]
    edge = validate_active_fem_profile(profile)["hard_edge_lens"]
    support = [edge["contributions"][k]["column"] for group in groups for k in group]
    # Keep 32 zero knots on either side of every winding. The cubic spline's
    # inverse tridiagonal tail there is below double precision on this uniform grid.
    if not np.allclose(np.diff(knots), knots[1]-knots[0], rtol=1e-8, atol=1e-12):
        raise ValueError("The split search requires uniform field knots")
    split = int(np.searchsorted(z, knots[max(0, min(r["start"] for r in support)-32)]))
    if not 0 < split < len(z)-1:
        raise ValueError("The relay must be downstream of the gun and upstream of the specimen")
    states, energy, full, radii, ep, r2, factor, polar = column_inputs(mesh, table, exits)
    if not polar:
        raise ValueError("A polar bore field is required")
    at, loss, _ = trace_column(states, energy, z[:split+1], mesh["radius"][:split],
                               np.array([0, split]), full[:2*split+1], radii, ep[:2*split+1], r2, factor, True)
    if np.any(loss < -1) or np.count_nonzero(loss == -1) < 3:
        raise ValueError("Insufficient or unresolved rays at the relay entrance")
    keep = loss == -1
    ids = entering[keep]
    energy = energy[keep] + (_potential(at[keep], ep[2*split], r2) - _potential(states[keep], ep[0], r2))
    at = at[keep]
    training = weights[ids]
    if strata is not None:
        selected = stratified_indices(training, strata)
        at, energy, ids = at[selected], energy[selected], ids[selected]
        training = np.full(strata, training.sum()/strata)
    tail = z[split:]
    nodes = np.sort(np.r_[tail, .5*(tail[1:]+tail[:-1])])
    field = full[2*split:].copy()
    inner = inner_coefficients(field)
    del full
    # Cache compact interpolated winding differences. Always verify the
    # resulting trial with a full trace using the original sampling command.
    responses = []
    for group in groups:
        delta = dict(schema=SCHEMA, reference=reference(profile),
                     current_A={k: 2*currents[k] for k in group})
        part = trial_table(profile, table, delta)["polar_field_T"]
        part -= table["polar_field_T"]
        part = column_samples(table, part)
        nonzero = np.flatnonzero(np.any(part, axis=(1, 2, 3)))
        if not len(nonzero):
            raise ValueError(f"No response for {group}")
        lo, hi = max(0, nonzero[0]-32), min(len(knots), nonzero[-1]+33)
        section = slice(np.searchsorted(nodes, knots[lo]), np.searchsorted(nodes, knots[hi-1], side="right"))
        values = CubicSpline(knots, part, axis=0)(nodes[section])
        RoundFlux(knots, radii, part).apply(nodes[section], values)
        responses.append((section, values, inner_coefficients(values)))
    last = np.zeros(len(groups))
    observation = np.array([0, len(tail)-1])

    def trace(x):
        for i in np.flatnonzero(x != last):
            section, response, inner_response = responses[i]
            field[section] += (x[i]-last[i])*response
            if len(inner):
                inner[section] += (x[i]-last[i])*inner_response
            last[i] = x[i]
        end, loss, _ = _trace_column(at, energy, tail, mesh["radius"][split:], observation, field,
                                     radii, ep[2*split:], r2, factor, True, None, inner)
        if np.any(loss != -1):
            raise ValueError("Trial would clip the training bundle or leave the field")
        return end

    baseline = trace(x0)
    angles = angle_scale*np.linalg.norm(baseline[:, 2:], axis=1)
    w = training / training.sum()
    scale = np.sqrt(len(w)*w)

    def residual(x):
        end = trace(x)
        xy = end[:, :2] * 1e9
        centered = xy - w@xy
        offset = (centered * scale[:, None]).ravel()
        angular = angle_weight*scale*(np.linalg.norm(end[:, 2:], axis=1)-angles)*1e3
        # Smooth fourth-moment surrogate for broad tails. The held-out
        # assessment always uses the actual 95th percentile at the surface.
        tail_cost = tail_weight*scale*np.sum(centered**2, axis=1)
        return np.r_[offset, angular, 1000*x[:2], tail_cost]

    def jacobian(x):
        f = residual(x)
        h = np.where(x+steps > bounds, -steps, steps)
        return np.column_stack([(residual(x+v)-f)/step for v, step in zip(np.diag(h), h)])

    result = least_squares(residual, x0, jac=jacobian, bounds=(-bounds, bounds),
                           max_nfev=evaluations, x_scale="jac", verbose=2)
    output = trial(result.x)
    output["fit"] = dict(seed=seed, launches=budget, evaluations=result.nfev,
                         termination=result.message, angle_weight_nm_per_mrad=angle_weight,
                         strata=strata, distinct_training_rays=len(np.unique(ids)),
                         tail_weight_per_nm=tail_weight, target_slope_scale=angle_scale,
                         before=landing_metrics(baseline, training, parents[ids]),
                         after=landing_metrics(trace(result.x), training, parents[ids]))
    output["qualification"] = "Training result only. Check held-out rays and conjugacy independently."
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--start", type=Path, help="A compatible relay trial as the initial estimate")
    parser.add_argument("--budget", type=int, default=1024)
    parser.add_argument("--seed", type=int, default=51)
    parser.add_argument("--evaluations", type=int, default=5)
    parser.add_argument("--angle-weight", type=float, default=12., help="Search penalty in nm per mrad")
    parser.add_argument("--strata", type=int, help="Equal-current quadrature points for the search")
    parser.add_argument("--tail-weight", type=float, default=0., help="Fourth-moment residual weight per nm")
    parser.add_argument("--angle-scale", type=float, default=1., help="Slope target relative to the starting trial")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    output = tune(load_profile(args.profile), args.budget, args.seed, args.evaluations,
                  load_profile(args.start) if args.start else None, args.angle_weight, strata=args.strata,
                  tail_weight=args.tail_weight, angle_scale=args.angle_scale)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
