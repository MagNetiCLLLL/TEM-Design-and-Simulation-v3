"""Fit the 300 kV Normal relay at fixed upstream drives and physical apertures.

Only the current search interpolates trajectory changes. Verify each selected
excitation with normal_transport and normal_wave on separate full populations.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from temsim.fem.large_angle_wave import _basis, _disk, _powers
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.relay import NORMAL_GEOMETRY, SCHEMA, reference, trial_currents
from temsim.fem.resources import limit_worker
from temsim.fem.window_study import WindowStudy
from temsim.paths import bundled_root

if __package__:
    from .flux_fit import _angle
    from .flux_wave import local_merit
    from .geometric_fit import Fit, InnerFit
    from .higher_order_fit import _relay, SCALES
    from .population_trace import prepare_population
else:
    from flux_fit import _angle
    from flux_wave import local_merit
    from geometric_fit import Fit, InnerFit
    from higher_order_fit import _relay, SCALES
    from population_trace import prepare_population


REFERENCE = bundled_root()/"docs/nanoprobe/data/relay_screen_trial.json"
TRAIN_COUNT, TRAIN_SEED = 16384, 8371
SCALE = np.array([1.,1.,30.,30.,60.,60.,.02,.02,.0001,.2,.2,.8,.8,1.,.01])
# Weights on six cumulative current cuts, two harmonics and three absolute peaks.
WEIGHTS = {
    "containment": [.115,.48,.27,.65,.9,1.2,.07,.075,.002,.012,.03],
    "sixfold": [.11,.53,.3,.96,1.15,1.3,.065,.21,.003,.01,.03],
    "balanced": [.24,.83,.37,1.15,1.4,1.8,.12,.18,.003,.016,.05],
}


def prepare(profile, cache, *, seed=TRAIN_SEED, count=TRAIN_COUNT):
    mesh, table, *rays = prepare_population(profile, angular=True, count=count, seed=seed,
                                           gun_cache=cache, record_gun=True)
    study = WindowStudy(profile, table)
    original = study.currents | trial_currents(profile, load_profile(REFERENCE))
    trace, _, factors, current, _, _ = _relay(mesh, table, study, study.compose(original), rays,
                                             original, inner_solver=InnerFit)
    trace.obs = np.searchsorted(trace.z, [1.448, 1.451, trace.z[-1]])
    fit = Fit(trace, factors, current)
    fit.scale = SCALE.copy()
    return fit, study


def recipe(profile, amps):
    """Use only the installed winding responses, holding the objective packs in series."""
    if np.shape(amps) != SCALE.shape or not np.isfinite(amps).all():
        raise ValueError("Missing or non-finite Normal drives")
    values = dict(zip(SCALES, np.asarray(amps, float).tolist()))
    result = dict(schema=SCHEMA, normal_geometry=NORMAL_GEOMETRY, reference=reference(profile),
                  current_A={key:values[key.partition("/")[0]] for key in profile["current_A"]
                             if key.partition("/")[0] in values},
                  qualification="Normal illumination simulation. Fixed original C1, C2 and objective geometry. "
                                "Linear magnetic response. No phase plate or energy filter.")
    trial_currents(profile, result)
    return result


def sixfold_rows(projection):
    """Project the orthogonal polynomial coefficients onto radial modes −6 and +6."""
    disk, area = _disk()
    powers = _powers(9)
    q = np.linalg.qr(_basis(disk, powers)*np.sqrt(area[:, None]), mode="reduced")[0]
    theta = np.arctan2(disk[:, 1], disk[:, 0])
    # Cartesian components gain one angular power from the radial basis.
    basis = np.vstack([(q*np.exp(-1j*m*theta[:, None])).reshape(-1, 64, len(powers)).sum(axis=1)/8.
                       for m in (-5, 7)])
    return basis @ projection


def terms(fit, end, jac):
    xy = (end-fit.weights @ end)[:, :2]*1.e9
    rows = fit.merit.terms(xy, jac[:, :2])
    if not hasattr(fit, "six"):
        fit.six = sixfold_rows(fit.merit.projection)
    value = fit.six @ np.column_stack([xy[:, 0]+1j*xy[:, 1], jac[:, 0]+1j*jac[:, 1]])
    return (*rows, np.vstack([value.real, value.imag]))


def image_cost(x, weights):
    """Smooth the D50/D95 neighborhoods, angular asymmetry and distant peaks."""
    if len(weights) != 11 or np.any(np.asarray(weights) < 0.):
        raise ValueError("Expected nonnegative Normal image weights")
    pitch = x[1]-x[0]
    r = np.hypot(x[None, :], x[:, None])
    radial = sum(a*expit((r-radius)/width) for a, radius, width in
                 zip(weights[:6], (.060,.29,.25,.5,.75,1.), (.009,.022,.015,.02,.024,.03)))
    ring = np.floor(r/.025).astype(int).ravel()
    z = (x[None, :]+1j*x[:, None])/np.maximum(r, 1.e-14)
    harmonics = [(w, (z**m).ravel()) for w, m in zip(weights[6:8], (3, 6))]
    peaks = [(w/pitch**2, expit((r-radius)/.008)) for w, radius in zip(weights[8:], (.5,.75,1.))]

    def evaluate(image):
        value = (image*radial).sum()
        deriv = radial.copy()
        for weight, phase in harmonics:
            a = image.ravel()*phase
            h = np.bincount(ring, a.real)+1j*np.bincount(ring, a.imag)
            mag = np.sqrt(abs(h)**2+1.e-9)
            value += weight*mag.sum()
            deriv += weight*(phase*(h.conj()/mag)[ring]).real.reshape(image.shape)
        for weight, mask in peaks:
            tail = mask*image
            norm = np.sum(tail**6)**(1/6)
            if norm > 0:
                value += weight*norm
                deriv += weight*mask*(tail/norm)**5
        return value, deriv
    return evaluate


def step(fit, amps, state, *, alpha, orders, reg, trust, cap, weights=None, bins=5):
    """Mean-energy geometric regression plus optional full-bandwidth wave objective."""
    y, jac, waist, dz = state
    w = fit.weights
    residual = np.vstack([np.sqrt(g)*r for g, r in zip(orders, terms(fit, y, jac))])
    angle, da = _angle(y, jac, w)
    flat = (jac[:, :2]*np.sqrt(w[:, None, None])).reshape(-1, len(amps))
    ridge = reg*np.diag([1.]*8+[.04]+[1.]*6)
    rows = np.vstack([residual[:, 1:], ridge, np.sqrt(trust)*flat, .2*da, .0001*dz])
    offset = np.r_[residual[:, 0], np.zeros(len(ridge)+len(flat)), .2*(angle-alpha), .0001*(waist-1451.)]
    if weights is None:
        delta = np.linalg.lstsq(rows, -offset, rcond=1.e-12)[0]
    else:
        fit.trace(amps, fit.ids[:1])
        params = dict(search_pixels=240, search_pitch_nm=.0115, energy_bins=bins)
        wave = local_merit(fit.trace.initial, fit.trace.energy, w, fit.trace.inner[-1, 0, 2],
                           y, jac[:, :2], params, image_cost=lambda axis: image_cost(axis, weights))
        m = np.linalg.inv(np.linalg.qr(np.vstack([rows, 2*flat]), mode="r"))
        r = rows @ m
        g, t = r.T @ r, r.T @ offset

        def objective(x):
            val, gx = wave(m @ x)
            return x @ (g @ x + 2*t)+val, 2*(g @ x + t)+gx @ m

        solution = minimize(objective, np.zeros(len(amps)), jac=True, method="BFGS",
                            tol=1.e-6, options=dict(maxiter=35))
        if not np.isfinite(solution.fun) or solution.fun > objective(np.zeros(len(amps)))[0]+1.e-9:
            raise ValueError("No local descent in the Normal wave model")
        delta = m @ solution.x
    return delta*min(1., cap/max(1.e-16, max(abs(delta*np.diag(ridge)/reg))))


def restore(fit, amps, state, delta):
    """Correct nonlinear drift of the target with physical current updates."""
    y, jac, _, _ = state
    xy = (y-fit.weights @ y)[:, :2]*1.e9
    target = xy+jac[:, :2] @ delta
    da = _angle(y, jac, fit.weights)[1]
    x = amps+fit.scale*delta
    ids = fit.ids[:100]
    w = fit.weights[ids]/fit.weights[ids].sum()
    model = jac[ids, :2]
    rows = np.vstack([(model-model.mean(axis=0)).reshape(-1, len(amps))/10., .1*da,
                      np.diag([.1,.1,.15,.15,.15,.15,.04,.04,.000002,.2,.2,.2,.2,.2,.2])])
    inv = np.linalg.pinv(rows, rcond=1.e-10)[:, :2*len(ids)+1]
    prior = np.inf
    for j in range(8):
        result = fit.trace(x, ids)
        diff = result[:, :2]*1.e9-target[ids]
        drift = _angle(result, jac[ids], w)[0]-_angle(y[ids], jac[ids], w)[0]-da @ delta
        error = np.r_[((diff-diff.mean(axis=0))/10.).ravel(), .1*drift]
        if np.linalg.norm(error) < .0003 or j == 7 or np.linalg.norm(error) > prior*1.4:
            break
        prior = np.linalg.norm(error)
        x -= fit.scale*(inv @ error)
    return x


def schedule(branch, extra=0):
    """Selected local search schedules. Keep the pupil unchanged at every step."""
    if branch not in ("containment", "sixfold") or not 0 <= extra <= 8:
        raise ValueError("Invalid Normal search branch or refinement count")
    count = 8 if branch == "containment" else 10
    cap = 3.
    for j in range(count):
        yield dict(alpha=29.7, orders=[1.,2.,1.,1.], reg=.001, trust=.1, cap=cap)
        cap = min(6., cap*1.2)
    for j in range(7):
        if branch == "containment":
            yield dict(alpha=29.73, orders=[1.,.6,1.,.4], reg=.006, trust=.15, cap=2.5,
                       weights=WEIGHTS[branch])
        else:
            yield dict(alpha=29.95, orders=[1.,1.25,1.,1.], reg=.004, trust=.12, cap=3.,
                       weights=[v*1.3 for v in WEIGHTS[branch]])
    for j in range(extra):
        yield dict(alpha=29.93, orders=[.65,.56,1.2,.7], reg=.004, trust=.11, cap=3.,
                   bins=9, weights=WEIGHTS["balanced"])


def checkpoint(history, settings):
    """Persist accepted excitations to permit exact field replay across solver versions."""
    if len(history) != len(settings)+1:
        raise ValueError("Include every step and its starting excitation")
    return dict(schema="normal-geometry-search-v1", training_seed=TRAIN_SEED, training_count=TRAIN_COUNT,
                controls=list(SCALES), scales_A=SCALE.tolist(), start_A=history[0].tolist(),
                steps=[dict(settings=cfg, accepted_A=amps.tolist()) for cfg, amps in zip(settings, history[1:])],
                objective="Geometric orders 1-9, 5-9, third and sixth harmonics, semiangle, waist drift, "
                          "smooth encircled-current cuts, two intensity harmonics and absolute distant peaks. "
                          "No energy selection, chromatic coefficient or energy sensitivity penalty.")


def search(fit, settings):
    amps = fit.trace.start.copy()
    fit.anchor(amps)
    history = [amps]
    for i, cfg in enumerate(settings):
        state = fit.derivative(amps)
        delta = step(fit, amps, state, **cfg)
        for level in range(6):
            try:
                candidate = restore(fit, amps, state, delta/(2**level))
                _, waist = fit.trace(candidate, fit.ids, with_waist=True)
            except ValueError:
                continue
            if 1400. < waist < 1507.:
                break
        else:
            raise ValueError("No feasible step in the local Normal relay model")
        amps = candidate
        history.append(amps)
        print("Normal fit step", i+1, "waist estimate", waist, flush=True)
    return history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--branch", choices=["containment","sixfold"], default="sixfold")
    parser.add_argument("--extra", type=int, default=0)
    parser.add_argument("--replay", type=Path, help="Use the recorded accepted sequence instead of a new fit")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output directory")
    limit_worker()
    profile = load_profile(default_fem_profile())
    fit, study = prepare(profile, args.gun_cache)
    if args.replay:
        record = load_profile(args.replay)
        if (record["schema"] != "normal-geometry-search-v1" or record["training_seed"] != TRAIN_SEED
                or record["training_count"] != TRAIN_COUNT or record["controls"] != list(SCALES)
                or not np.array_equal(fit.trace.start, record["start_A"])):
            raise ValueError("The checkpoint does not match the Normal reference")
        amps = np.array(record["steps"][-1]["accepted_A"])
    else:
        settings = list(schedule(args.branch, args.extra))
        history = search(fit, settings)
        record = checkpoint(history, settings)
        amps = history[-1]
    result = recipe(profile, amps)
    field = study.compose(study.currents | result["current_A"])
    end = fit.trace(amps, fit.index)
    errors = terms(fit, end, np.empty((len(end), 4, 0)))
    check = dict(field_sha256=str(field["field_sha"]), arrivals=len(end),
                 sample_pA=float(fit.current.sum()*1.e6),
                 geometric_rms_nm={k:float(np.linalg.norm(row[:, 0])) for k, row in
                                   zip(("orders_1_9","orders_5_9","threefold","sixfold"), errors)})
    args.output.mkdir(parents=True)
    for name, item in (("relay", result), ("checkpoint", record), ("training", check)):
        (args.output/(name+".json")).write_text(json.dumps(item, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Training", check)


if __name__ == "__main__":
    main()
