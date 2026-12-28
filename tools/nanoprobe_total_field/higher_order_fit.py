"""Refine the Large Angle quadrature checkpoint on a current-weighted gun sample.

Only the derivative search uses a local polynomial surrogate. Independent
acceptance requires the full-field replay including all stops and beam history.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from numpy.polynomial.chebyshev import chebvander
from scipy.interpolate import CubicSpline
from scipy.linalg import qr
from scipy.optimize import minimize
from scipy.special import expit

from temsim.fem.illumination import effective_source_mm, read_lenses, restrict_aperture, set_lenses
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.pupil_corrector import potential
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.fem.threefold import ThreefoldMerit
from temsim.fem.window_study import WindowStudy
from temsim.paths import bundled_root
from temsim.physics.beam_statistics import _weighted_quantile
from temsim.physics.bore_interpolation import column_samples, inner_coefficients
from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.fem_source_sampling import landing_metrics
from temsim.physics.fem_inner_batch import trace_batch
from temsim.physics.joint_fem_column import RoundFlux, column_inputs

if __package__:
    from .large_angle_aperture import incident
else:
    from large_angle_aperture import incident


# Local search scales in A, independent of current sign. OL packs are in series.
SCALES = {
    "probe_hp1_hexapole": 1., "probe_hp2_hexapole": 1.,
    "probe_hpol_hexapole_x": 30., "probe_hpol_hexapole_y": 30.,
    "probe_hpc_hexapole_x": 500., "probe_hpc_hexapole_y": 500.,
    "qpolx": .006, "qpoly": .006, "objective_lens": .00002,
    "probe_tl22_lens": .12, "probe_tl21_lens": .15, "adapter_lens": .65,
    "probe_tl12_lens": .8, "mini_condenser": .6, "condenser_lens_3": .001,
}
OL = list(SCALES).index("objective_lens")
C3 = list(SCALES).index("condenser_lens_3")
UNITS = np.array([1.e9, 1.e9, 1.e3, 1.e3])  # m and slopes to nm and millislopes


def _sensitivity_basis(states, rigidity_factor, weights, *, pupil_scale=None):
    """Sample the incident pupil, energy spread and finite source displacement."""
    radius, drift = (.0001225, .04178) if pupil_scale is None else pupil_scale
    u, v = states[:, 2:].T/radius
    x, y = chebvander(u, 11), chebvander(v, 11)
    energy = (rigidity_factor/np.mean(rigidity_factor)-1.)*1.e6
    dx, dy = (states[:, :2]-drift*states[:, 2:]).T*1.e8
    columns = [scale*x[:, j]*y[:, n-j] for scale, order in ((1., 11), (energy, 5), (dx, 4), (dy, 4))
               for n in range(order+1) for j in range(n+1)]
    basis = np.column_stack(columns)
    pool = np.unique(np.r_[np.arange(0, len(states), 4), np.arange(3, len(states), 5)])
    if len(pool) < len(columns) or len(states) % 2 or not np.array_equal(weights[::2], weights[1::2]):
        raise ValueError("Require a transmitted population of intact, equally weighted launch pairs")
    q = np.linalg.qr(basis[pool], mode="reduced")[0]
    pivots = qr(q.T, pivoting=True, mode="economic")[2][:len(columns)]
    # Include both legs of current-stratified pairs and the highest current rays.
    cumulative = np.cumsum(weights[::2])
    count = (260-len(columns))//2
    pairs = 2*np.searchsorted(cumulative, (np.arange(count)+.5)*cumulative[-1]/count)
    ids = np.unique(np.r_[pool[pivots], pairs, pairs+1, np.argsort(-weights)[:24]])
    return ids, basis, np.linalg.pinv(basis[ids], rcond=1.e-11)


def _loss(xy, response, w, angle, angle_derivative, sigma, t, target=34.97, *,
          median_weight=0., halo_weight=0.):
    """Implicit derivative of the soft current quantile, plus RMS and angle costs."""
    displacement = xy + response @ t
    radius = np.linalg.norm(displacement, axis=1)
    q = _weighted_quantile(radius, w, .95)
    for _ in range(7):
        f = expit((radius-q)/sigma)
        err = w @ f-.05
        if abs(err) < 1.e-12:
            break
        q += np.clip(sigma*err/(w @ (f*(1.-f))+1.e-15), -.02, .02)
    f = expit((radius-q)/sigma)
    p = w*f*(1.-f)
    p /= p.sum()+1.e-20
    rms = np.sqrt(w @ (radius*radius))
    drift = angle + angle_derivative @ t - target
    value = q + 1.08*rms + .00028*(t @ t) + .32*drift**2
    # The geometric core and current outside a 0.5 nm diameter are search
    # proxies. Selection also checks the actual propagated wave image.
    if median_weight:
        med = _weighted_quantile(radius, w, .5)
        scale = .5*sigma
        for _ in range(8):
            core = expit((radius-med)/scale)
            change = w @ core-.5
            if abs(change) < 1.e-12:
                break
            med += np.clip(scale*change/(w @ (core*(1.-core))+1.e-15), -.02, .02)
        core = expit((radius-med)/scale)
        dm = w*core*(1.-core)
        p += median_weight*dm/(dm.sum()+1.e-20)
        value += median_weight*med
    if halo_weight:
        outside = expit((radius-.25)/sigma)
        p += halo_weight*w*outside*(1.-outside)/sigma
        value += halo_weight*(w @ outside)
    gradient = np.einsum("i,ij,ijk->k", p/(radius+1.e-15)+1.08*w/rms, displacement, response)
    return value, gradient + .00056*t + .64*drift*angle_derivative


def _step(ray, jac, w, amps, sigma, *, penalty=None, target=34.97, c3_limit=-5.472,
          median_weight=0., halo_weight=0.):
    xy, v = ray[:, :2], ray[:, 2:]
    response = np.ascontiguousarray(jac[:, :2])
    angle = np.arctan(np.linalg.norm(v, axis=1)/1000.)*1000.
    q = _weighted_quantile(angle, w, .95)
    edge = w*np.exp(-((angle-q)/.55)**2)
    edge /= edge.sum()
    da = np.einsum("i,ij,ijk->k", edge, v/np.linalg.norm(v, axis=1)[:, None], jac[:, 2:])
    flat = response.reshape(-1, len(amps))
    matrix = flat.T @ (flat*np.repeat(w, 2)[:, None]) + np.outer(da, da) + np.eye(len(amps))*.00028
    transform = np.linalg.inv(np.linalg.cholesky(matrix).T)
    if penalty is not None:
        error, sensitivity = penalty(xy, response)

    def solve(mapping):
        def objective(s):
            step = mapping @ s
            value, gradient = _loss(xy, response, w, q, da, sigma, step, target,
                                    median_weight=median_weight, halo_weight=halo_weight)
            if penalty is not None:
                residual = error + sensitivity @ step
                value += residual @ residual
                gradient += 2.*residual @ sensitivity
            return value, gradient @ mapping
        fit = minimize(objective, np.zeros(mapping.shape[1]), jac=True, method="BFGS",
                       tol=1.e-6, options=dict(maxiter=32))
        if not np.isfinite(fit.fun) or fit.fun > objective(np.zeros(mapping.shape[1]))[0]+1.e-10:
            raise ValueError("No finite descent step")
        return mapping @ fit.x

    delta = solve(transform)
    # Limit the upstream drift of the third waist. Full traces check the actual interval.
    if amps[C3] + delta[C3]*SCALES["condenser_lens_3"] < c3_limit:
        tangent = np.linalg.qr(transform[[C3]].T, mode="complete")[0][:, 1:]
        delta = solve(transform @ tangent)
    return delta


def refine(trace, initial, factor, weights, start, steps=7, *, pupil_scale=None, callback=None, **objective):
    """Use the complete reference landing population and interpolate only changes."""
    w = weights/weights.sum()
    ids, basis, inverse = _sensitivity_basis(initial, factor, w, pupil_scale=pupil_scale)
    all_ids = np.arange(len(w))
    base = trace(start, all_ids)*UNITS
    amps = start.copy()
    scales = np.array(list(SCALES.values()))

    def predict(subset):
        return base + basis @ (inverse @ (subset*UNITS-base[ids]))

    for iteration in range(steps):
        sample = trace(amps, ids)
        ray = predict(sample)
        ray -= w @ ray
        h = 2.e-4
        diff = np.stack([(trace(amps+step, ids)-sample)*(UNITS/h) for step in np.diag(scales*h)], axis=-1)
        jac = (basis @ (inverse @ diff.reshape(len(ids), -1))).reshape(len(w), 4, len(amps))
        jac -= np.einsum("i,ijk->jk", w, jac)
        delta = _step(ray, jac, w, amps, .027*(1.+max(0., (4.-iteration)/4.)), **objective)
        amps += delta*scales
        # Match the predicted landing focus after the nonlinear step with the real OL response.
        target = ray[:, :2]+jac[:, :2] @ delta
        axis = jac[:, :2, OL]
        for _ in range(2):
            trial = predict(trace(amps, ids))[:, :2]
            err = trial - w @ trial - target
            correction = (-np.einsum("i,ij,ij->", w, err, axis) /
                          np.einsum("i,ij,ij->", w, axis, axis)*scales[OL])
            amps[OL] += correction
            if abs(correction) < 1.e-8:
                break
        print("Refinement step", iteration+1, "of", steps, flush=True)
        if callback is not None:
            callback(iteration, amps.copy(), predict(trace(amps, ids))/UNITS)
    return amps, trace(amps, all_ids)


def _relay(mesh, table, study, trial, rays, settings, *, objective_modes=(), inner_solver=None):
    """Reuse the verified C1/C2 prefix, with a full RK field and physical stops after 860 mm."""
    exits, entering, weight, parents = rays
    states, energy, field, radii, ep, r2, factor, polar = column_inputs(mesh, trial, exits)
    knots = table["z_m"]
    if not polar or not np.allclose(np.diff(knots), knots[1]-knots[0], rtol=1.e-8, atol=1.e-12):
        raise ValueError("Require uniform polar field knots")
    z = mesh["z"]
    split = int(np.searchsorted(z, .860))
    prefix = field[:2*split+1]
    at, loss, _ = trace_batch(states, energy, z[:split+1], mesh["radius"][:split],
                              np.array([0, split]), prefix, radii, ep[:2*split+1], r2, factor,
                              True, None, inner_coefficients(prefix), vector=inner_solver is not None)
    if np.any(loss < -1):
        raise ValueError("Unresolved upstream trajectories")
    live = loss == -1
    ids = entering[live]
    if len(ids) % 2 or np.any(ids[::2] ^ 1 != ids[1::2]):
        raise ValueError("Broken antipodal launch pairs")
    energy = energy[live] + potential(at[live], ep[2*split], r2) - potential(states[live], ep[0], r2)
    initial = at[live]
    tail = z[split:]
    nodes = np.sort(np.r_[tail, .5*(tail[:-1]+tail[1:])])
    field = field[2*split:].copy()
    inner = inner_coefficients(field)
    groups = [[k for k in settings if k.partition("/")[0] == key] for key in SCALES]
    # Optional boundary modes are increments from the trial's objective
    # field. Their zero point keeps all pre-existing fits byte-compatible.
    last = np.array([settings[g[0]] for g in groups]+[0.]*len(objective_modes))
    responses = []
    for i in range(len(groups)+len(objective_modes)):
        if "coil_spectrum" in trial and (i == OL or i >= len(groups)):
            from temsim.fem.objective_coil import START_MM, component, read_basis
            basis = read_basis()
            spectrum = (basis[:, 0] if i == OL else basis[:, 1:] @ objective_modes[i-len(groups)])
            section = slice(np.searchsorted(nodes, .001*START_MM), None)
            values = component(nodes[section], radii, field.shape[2], spectrum)
            responses.append((section, values, inner_coefficients(values)))
            continue
        if i < len(groups):
            unit = dict.fromkeys(study.currents, 0.) | dict.fromkeys(groups[i], 1.)
            samples = column_samples(study.compose(unit))
        else:
            from temsim.fem.objective_field import START_MM, direct_field
            section = slice(np.searchsorted(nodes, .001*START_MM), None)
            values = direct_field(nodes[section], radii, field.shape[2], objective_modes[i-len(groups)])
            responses.append((section, values, inner_coefficients(values)))
            continue
        active = np.flatnonzero(np.any(samples, axis=(1, 2, 3)))
        # Match the compact spline support and round-flux adjustment of relay_fit.
        lo, hi = max(0, active[0]-32), min(active[-1]+32, len(knots)-1)
        if knots[lo] <= nodes[0]:
            raise ValueError("A varied winding affects the cached upstream states")
        section = slice(np.searchsorted(nodes, knots[lo]), np.searchsorted(nodes, knots[hi], side="right"))
        values = CubicSpline(knots, samples, axis=0)(nodes[section])
        RoundFlux(knots, radii, samples).apply(nodes[section], values)
        responses.append((section, values, inner_coefficients(values)))
    obs = np.array([0, len(tail)-1])

    def trace(amps, indices):
        for j in np.flatnonzero(amps != last):
            section, block, coefficients = responses[j]
            field[section] += (amps[j]-last[j])*block
            inner[section] += (amps[j]-last[j])*coefficients
            last[j] = amps[j]
        result, stop, _ = trace_batch(initial[indices], energy[indices], tail, mesh["radius"][split:],
                                      obs, field, radii, ep[2*split:], r2, factor, True, None, inner)
        if np.any(stop != -1):
            raise ValueError("Search would lose a ray or leave the solved field")
        return result

    if inner_solver is not None:
        if np.any(ep[2*split:]) or not polar:
            raise ValueError("The specialized fit requires a purely magnetic polar field")
        trace = inner_solver(initial, energy, tail, mesh["radius"][split:], radii[1], factor, inner,
                             [(s, coeff) for s, _, coeff in responses], last)
    return trace, initial, factor/np.sqrt(energy*(energy+2.*REST_EV)), weight[ids], parents[ids], energy


def threefold_refit(profile, data, cache, *, cc=False):
    """Repeat the joint refinement after selecting the new upstream conjugates."""
    source, destination = ("threefold", "cc") if cc else ("higher_order", "threefold")
    base = load_profile(data / f"large_angle_{source}/proposal.json")
    config = load_profile(data / f"large_angle_{destination}/checkpoint.json")
    if (config["schema"] != f"{destination}-quadrature-v1"
            or config["starting_A"].keys() != SCALES.keys()
            or profile["refinement"]["magnetic"]["material_model"] != "linear"
            or base["c1_diameter_um"] != 200.):
        raise ValueError("Require the installed linear Large Angle calibration")
    # Verify the source, series wiring and field basis before adjusting either winding.
    trial_fields(profile, base)
    mesh, table, rays, _ = incident(profile, cache, config["count"], config["seed"], 200.)
    # The reference pencil must still see its original aperture.
    reference_mesh = dict(mesh, radius=mesh["radius"].copy())
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, config["diameter_um"])
    study = WindowStudy(profile, table)
    settings = set_lenses(base["current_A"], {"C1": config["C1_A"], "C2": config["C2_A"]})
    trace, initial, factors, weights, parents, energies = _relay(
        mesh, table, study, study.compose(settings), rays, settings)
    start = np.array([config["starting_A"][key] for key in SCALES])
    merit = ThreefoldMerit(initial, energies, weights, threefold_weight=config["threefold_weight"],
                           energy_weight=config["energy_weight"])
    amps, end = refine(trace, initial, factors, weights, start, config["steps"],
                       pupil_scale=merit.scale, penalty=merit,
                       c3_limit=start[C3]+config.get("relative_c3_limit_A", -.0008),
                       median_weight=config.get("median_weight", 0.), halo_weight=config.get("halo_weight", 0.),
                       target=config["angle_target_mrad"])
    if cc:
        # The training diffraction sweep selected a physical OL current
        # increment. Reintegrate the rays rather than translating the image.
        amps[OL] += config["objective_trim_A"]
        end = trace(amps, np.arange(len(weights)))
    updates = dict(zip(SCALES, amps.tolist()))
    currents = {k: updates.get(k.partition("/")[0], v) for k, v in settings.items()}
    plan = dict(base, count=config["count"], seed=config["seed"], current_A=currents,
                lenses_A=read_lenses(currents), foil_diameter_um=config["diameter_um"],
                field_sha256=str(study.compose(currents)["field_sha"]))
    del plan[source+"_correction"]
    details = plan[destination+"_correction"] = dict(
        schema=f"large-angle-{destination}-v1", baseline_field_sha256=base["field_sha256"],
        training_count=config["count"], training_seed=config["seed"],
        target_alpha95_mrad=35., target_column_waists=5, training_error=merit.measure(end),
        method="Joint angular and chromatic refinement. Validate separately by full replay.")
    if cc:
        if __package__:
            from .cc_measure import _pencil, _trace
        else:
            from cc_measure import _pencil, _trace
        pencil = _pencil(mesh["z"][0]-.001*effective_source_mm(rays[0]))
        old, new = [_trace(profile, reference_mesh, rays[0][:1], item, pencil, .25)[0]
                    for item in (base, plan)]
        if abs(new["cc_mm"]) >= abs(old["cc_mm"]):
            raise ValueError("Refinement lost the reduction in fixed-exit Cc")
        details.update(training_cc_mm=new["cc_mm"], reference_cc_mm=old["cc_mm"])
    print("Training only", landing_metrics(end, weights, parents))
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Unused proposal file")
    parser.add_argument("--gun-cache", type=Path, required=True)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--threefold", action="store_true",
                        help="Use the new condenser settings, third harmonics and energy derivative")
    choice.add_argument("--cc", action="store_true",
                        help="Refine core and tails on the lower Cc branch and verify the pencil derivative")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    limit_worker()
    profile = load_profile(default_fem_profile())
    data = bundled_root() / "docs/nanoprobe/data"
    if args.threefold or args.cc:
        plan = threefold_refit(profile, data, args.gun_cache, cc=args.cc)
        with args.output.open("x", encoding="utf-8") as out:
            json.dump(plan, out, indent=2, allow_nan=False)
            out.write("\n")
        return
    base = load_profile(data / "large_angle_corrected/holdout_c1/proposal.json")
    checkpoint = load_profile(data / "large_angle_higher_order/checkpoint.json")
    trial, diameter = trial_fields(profile, base)
    if (checkpoint["schema"] != "large-angle-quadrature-start-v1"
            or checkpoint["current_A"].keys() != SCALES.keys()
            or (checkpoint["training_count"], checkpoint["training_seed"]) != (base["count"], base["seed"])
            or (diameter, base["c1_diameter_um"]) != (13., 200.)
            or profile["refinement"]["magnetic"]["material_model"] != "linear"):
        raise ValueError("The saved start requires its original Large Angle training conditions")
    mesh, table, rays, _ = incident(profile, args.gun_cache, base["count"], base["seed"], 200.)
    request = load_profile(input_file(profile, "electrodes"))["request"]
    foil, = [r for r in request["rings"] if r["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, diameter)
    study = WindowStudy(profile, table)
    trace, initial, factors, weights, parents, _ = _relay(mesh, table, study, trial, rays, base["current_A"])
    start = np.array([checkpoint["current_A"][k] for k in SCALES])
    amps, end = refine(trace, initial, factors, weights, start)
    updates = dict(zip(SCALES, amps.tolist()))
    currents = {k: updates.get(k.partition("/")[0], v) for k, v in base["current_A"].items()}
    plan = dict(base, current_A=currents, lenses_A=read_lenses(currents),
                field_sha256=str(study.compose(currents)["field_sha"]))
    del plan["large_angle_correction"], plan["fixed_current_source"]
    plan["higher_order_correction"] = dict(
        schema="large-angle-higher-order-v1", baseline_field_sha256=base["field_sha256"],
        training_count=base["count"], training_seed=base["seed"],
        target_alpha95_mrad=35., target_column_waists=5,
        method="Seven steps from the azimuthal quadrature checkpoint. Validate separately with a full replay.")
    with args.output.open("x", encoding="utf-8") as out:
        json.dump(plan, out, indent=2, allow_nan=False)
        out.write("\n")
    print("Training only", landing_metrics(end, weights, parents))


if __name__ == "__main__":
    main()
