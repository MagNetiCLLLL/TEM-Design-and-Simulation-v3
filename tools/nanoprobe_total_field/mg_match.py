"""Match a regulated MG gun to the fixed Normal B column by magnetic excitation only.

Use the installed trajectories and pupil sensitivities for the search. Retrace
the selected setting with the full aperture/field solver on separate seeds.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

from temsim.fem import illumination_mesh, normal_default
from temsim.fem.illumination import compose_field, effective_source_mm, read_lenses, restrict_aperture
from temsim.fem.profiles import input_file
from temsim.fem.split_condenser import SplitCondenser
from temsim.physics.fem_source_sampling import landing_metrics
from tools.nanoprobe_total_field import normal_fit as nf
from tools.nanoprobe_total_field.dual_gap_fit import configuration
from tools.nanoprobe_total_field.higher_order_fit import C3, OL, _loss

ACTIVE = np.delete(np.arange(len(nf.SCALE)), OL)
SEED = 93671
COUNT = 16384


def prepare(profile, cache, *, count=COUNT, seed=SEED):
    illumination_mesh.verify_inputs(profile)
    mesh, table, *rays = nf.prepare_population(
        profile, angular=True, count=count, seed=seed, gun_cache=cache, record_gun=True, mg_feg=True)
    illumination_mesh.check_transport(mesh["z"], .5)
    rings = nf.load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [f for f in rings if f["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, normal_default.APERTURE_UM)
    study = nf.WindowStudy(profile, table)
    drives = normal_default.dual_gap_drives(profile)
    split = SplitCondenser(profile, table, pitch_mm=normal_default.DUAL_PITCH_MM, return_plate=True)
    field = compose_field(study, drives, split)
    print("Gun conjugate mm", effective_source_mm(rays[0]), flush=True)
    trace, _, factors, current, _, _ = nf._relay(mesh, table, study, field, rays, drives, inner_solver=nf.InnerFit)
    trace.obs = np.searchsorted(trace.z, [1.448, 1.451, trace.z[-1]])
    fit = nf.Fit(trace, factors, current)
    fit.scale = nf.SCALE.copy()
    return fit, read_lenses(drives)


def centered(y, w):
    return (y - w @ y)*[1.e9, 1.e9, 1.e3, 1.e3]


def metrics(fit, amp):
    if amp[OL] != fit.trace.start[OL]:
        raise ValueError("Objective postfield must remain fixed")
    fit.anchor(amp)
    report = landing_metrics(fit.base, fit.current, fit.index//2)
    return {k: report[k] for k in ("d50_nm", "d95_nm", "alpha95_mrad", "rms_radius_nm", "sample_pA")} | {
        "focus_nm": report["linear_focus"]["rms_offset_nm"]}


def trim(fit, amp, *, column=C3):
    """Null the position–angle correlation at the physical object plane."""
    ids = fit.ids
    w = fit.weights[ids]/fit.weights[ids].sum()
    def focus(current):
        xy = centered(fit.trace(current, ids), w)
        return np.sum(w[:, None]*xy[:, :2]*xy[:, 2:])/np.sum(w[:, None]*xy[:, 2:]**2)
    x = amp.copy()
    eps = fit.scale[column]*1.e-5
    error = focus(x)
    for _ in range(6):
        if abs(error) < 1.e-7:
            break
        perturb = x.copy()
        perturb[column] += eps
        x[column] -= eps*error/(focus(perturb)-error)
        error = focus(x)
    return x


def derivative(fit, x):
    end, jac, _, _ = fit.derivative(x)
    angle, da = nf._angle(end, jac, fit.weights)
    return centered(end, fit.weights), jac, angle, da


def step(fit, state, target, ridge, sigma, core):
    y, jac, angle, da = state
    xy, response, w = y[:, :2], np.ascontiguousarray(jac[:, :2, ACTIVE]), fit.weights
    # Condition the local problem in measured landing coordinates. The
    # objective packs are excluded from the solve and the nonlinear trim.
    penalty = np.eye(len(ACTIVE))*ridge
    rows = np.vstack([(response*np.sqrt(w[:, None, None])).reshape(-1, len(ACTIVE)),
                      penalty, da[ACTIVE]])
    transform = np.linalg.inv(np.linalg.qr(rows, mode="r"))
    def merit(u):
        t = transform @ u
        v, g = _loss(xy, response, w, angle, da[ACTIVE], sigma, t, target=target, median_weight=core)
        return v + ridge**2*(t@t), (g+2.*ridge**2*t) @ transform
    result = minimize(merit, np.zeros(len(ACTIVE)), method="BFGS", jac=True,
                      options=dict(gtol=1.e-6, maxiter=50))
    if not np.isfinite(result.fun) or result.fun > merit(np.zeros(len(ACTIVE)))[0]:
        raise ValueError("No descent from relay search")
    delta = np.zeros(len(nf.SCALE))
    delta[ACTIVE] = transform @ result.x
    return delta


def restore(fit, amp, state, delta):
    """Restore the predicted landing map on actual magnetic trajectories."""
    y, jac, _, da = state
    ids = fit.ids
    goal = y[ids, :2]+jac[ids, :2] @ delta
    x = amp+fit.scale*delta
    model = jac[ids, :2][:, :, ACTIVE]
    rows = np.vstack([(model-model.mean(axis=0)).reshape(-1, len(ACTIVE)),
                      4.*da[ACTIVE], np.eye(len(ACTIVE))*.35])
    inv = np.linalg.pinv(rows, rcond=1.e-11)[:, :2*len(ids)+1]
    prior = np.inf
    for _ in range(8):
        result = fit.trace(x, ids)
        diff = result[:, :2]*1.e9-goal
        angle = np.mean(np.linalg.norm(result[:, 2:], axis=1))*1.e3
        goal_angle = np.mean(np.linalg.norm(y[ids, 2:]+jac[ids, 2:] @ delta, axis=1))
        err = np.r_[(diff-diff.mean(axis=0)).ravel(), 4.*(angle-goal_angle)]
        err_norm = np.linalg.norm(err)
        if err_norm < .001 or err_norm > prior*1.4:
            break
        prior = err_norm
        x[ACTIVE] -= fit.scale[ACTIVE]*(inv @ err)
    return x


def search(cache, output, steps=6, *, explore=True):
    profile = nf.load_profile(nf.default_fem_profile())
    output.mkdir(parents=True, exist_ok=False)
    fit, lenses = prepare(profile, cache)
    start = fit.trace.start.copy()
    def record(label, amp):
        result = metrics(fit, amp)
        d = configuration(profile, lenses["C1"], lenses["C2"], amp)
        print(label, result, "C3", amp[C3], flush=True)
        (output/(label+".json")).write_text(json.dumps(d, indent=2, allow_nan=False)+"\n", encoding="utf8")
        (output/(label+"-metrics.json")).write_text(json.dumps(result, indent=2)+"\n", encoding="utf8")
        return result
    record("before", start)
    x = trim(fit, start)
    record("trim", x)
    for i in range(steps):
        state = derivative(fit, x)
        delta = step(fit, state, 29.85, .025, max(.006, .025*.6**i), 1.3)
        print("step", i, delta, flush=True)
        delta *= min(1., .25/max(1.e-16, np.max(abs(delta))))
        x = restore(fit, x, state, delta)
        record(f"fit-{i+1}", x)
    if not explore:
        return
    reference = x.copy()
    for branch, target, core in (("balanced", 30.30, 1.35), ("outer", 30.30, .52),
                                  ("centre", 30.30, 2.5), ("high", 30.47, 1.3)):
        x = reference.copy()
        fit.anchor(x)
        for i, width in enumerate((.025, .021, .016, .012, .009)):
            state = derivative(fit, x)
            delta = step(fit, state, target, .019, width, core)
            delta *= min(1., .5/max(1.e-16, np.max(abs(delta))))
            x = restore(fit, x, state, delta)
            record(f"{branch}-{i+1}", x)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--steps", type=int, default=6)
    search(**vars(p.parse_args()))
