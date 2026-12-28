"""Refine the installed Normal relay with explicit polar C50 and degree 6–8 terms."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import e, h
from scipy.optimize import minimize

from temsim.fem.large_angle_wave import _basis, _disk, _powers, wavelength_nm
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.paths import bundled_root

if __package__:
    from .normal_fit import prepare, recipe, terms, restore, image_cost, SCALES, _angle, local_merit
else:
    from normal_fit import prepare, recipe, terms, restore, image_cost, SCALES, _angle, local_merit

PRIOR = bundled_root()/"docs/nanoprobe/data/normal_geometry"
OL = list(SCALES).index("objective_lens")


def polar_matrix(q):
    """Cartesian gradient columns, normalized for radial contributions at 30 mrad."""
    radius = abs(q)
    direction = q/np.maximum(radius, 1.e-30)
    angular = [direction**i for i in range(11)]
    columns = []
    for n in range(10):
        z = direction*radius**n
        for m in range((n+1) % 2, n+2, 2):
            f = angular[m]
            if (n, m) == (5, 0):
                index = len(columns)
            columns.append(z*(f.real-1j*(m/(n+1))*f.imag))
            if m:
                columns.append(z*(f.imag+1j*(m/(n+1))*f.real))
    return np.column_stack(columns), index


def c50(fit, y, jac, bz):
    """Differentiate a degree-nine gradient fit including the varying angular pupil.

    Search uses an 18 by 64 quadrature on the incident disk. The full
    measurement uses 44 by 192. The angular coordinates, positions and
    derivatives are centered before projection. Result is C50 * 0.030**5 in nm.
    """
    w = fit.weights
    if not hasattr(fit, "c50_disk"):
        disk, area = _disk()
        basis = _basis(disk, _powers(9))
        r = np.linalg.qr(basis*np.sqrt(area[:, None]), mode="r")
        projection = np.linalg.solve(r, fit.merit.projection)
        fit.c50_disk = (basis, projection, np.sqrt(area))
    basis, projection, scale = fit.c50_disk
    v = y[:, 2:]
    cos = (1.+np.sum(v**2, axis=1))**(-.5)
    u = v[:, 0]+1j*v[:, 1]
    du = (jac[:, 2]+1j*jac[:, 3])*1.e-3
    alpha = np.column_stack([u*cos, du*cos[:, None]-u[:, None]*(cos**3)[:, None]*(u[:, None].conj()*du).real])
    x = np.column_stack([(y[:, 0]+1j*y[:, 1])*1.e9, jac[:, 0]+1j*jac[:, 1]])
    alpha += (-.5e-18j*e/h*wavelength_nm(w @ fit.trace.energy))*bz*x
    coeff = projection @ alpha
    q = (basis[:, 1:] @ coeff[1:])/.030
    target = basis @ (projection @ (x-w @ x))
    def stack(v):
        z = v*scale[:, None]
        return np.vstack((z.real, z.imag))

    matrix, idx = polar_matrix(q[:, 0])
    a = stack(matrix)
    t = stack(target)
    inv = np.linalg.pinv(a, rcond=1.e-11)
    beta = inv @ t[:, 0]
    residual = t[:, 0]-a @ beta
    dual = inv[idx]
    right = inv @ dual
    result = dual @ t
    for j in range(1, q.shape[1]):
        dq = q[:, j]
        step = 1.e-5/max(abs(dq).max(), 1.e-10)
        change = stack(polar_matrix(q[:, 0]+step*dq)[0]-polar_matrix(q[:, 0]-step*dq)[0])/(2*step)
        result[j] += residual @ (change @ right)-dual @ (change @ beta)
    return result


def direction(fit, amps, state, *, degrees, symmetry, polar, alpha=29.96, reg=.001,
              trust=.12, cap=5., image=None, bins=5, pixels=240, pitch=.0115, angle_weight=.22,
              goals=None, trial_cost=None):
    y, jac, waist, dz = state
    fit.trace(amps, fit.ids[:1])
    bz = fit.trace.inner[-1, 0, 2]
    geo, _, third, sixth = terms(fit, y, jac)
    order = np.repeat(np.sum(_powers(9)[1:], axis=1), 2)
    factors = np.asarray(degrees)[order-1]
    polar_row = c50(fit, y, jac, bz)
    cost = np.vstack([factors[:, None]*geo, symmetry[0]*third, symmetry[1]*sixth, polar*polar_row])
    w = fit.weights
    ang, da = _angle(y, jac, w)
    flat = (jac[:, :2]*np.sqrt(w[:, None, None])).reshape(-1, len(amps))
    penalty = np.ones(len(amps))
    penalty[OL] = .04
    rows = np.vstack([cost[:, 1:], reg*np.diag(penalty), np.sqrt(trust)*flat, angle_weight*da, .00005*dz])
    offset = np.r_[cost[:, 0], np.zeros(len(amps)+len(flat)), angle_weight*(ang-alpha), .00005*(waist-1470.)]
    if image is None and trial_cost is None:
        delta = np.linalg.lstsq(rows, -offset, rcond=1.e-12)[0]
    else:
        params = dict(search_pixels=pixels, search_pitch_nm=pitch, energy_bins=bins)
        if trial_cost is None:
            wave = local_merit(fit.trace.initial, fit.trace.energy, w, bz, y, jac[:, :2], params,
                               image_cost=lambda axis: image_cost(axis, image))
        else:
            wave = trial_cost(y, bz, jac[:, :2])
        m = np.linalg.inv(np.linalg.qr(np.vstack([rows, 2*flat]), mode="r"))
        r = rows @ m
        g, t = r.T @ r, r.T @ offset

        limits = []
        if goals is not None:
            metric = [polar_row[None], *(geo[order == k] for k in (6, 7, 8)), third, sixth]
            for block, (goal, strength) in zip(metric, goals, strict=True):
                limits.append((block[:, 0], block[:, 1:] @ m, goal, strength))

        def objective(x):
            val, gx = wave(m @ x)
            f = x @ (g @ x + 2*t)+val
            df = 2*(g @ x + t)+gx @ m
            for raw, mat, threshold, weight in limits:
                v = raw+mat @ x
                norm = np.linalg.norm(v)
                if norm > threshold:
                    f += (weight*(norm-threshold))**2
                    df += (2*weight**2*(1-threshold/norm))*(v @ mat)
            return f, df

        result = minimize(objective, np.zeros(len(amps)), jac=True, method="BFGS",
                          tol=1.e-6, options=dict(maxiter=32))
        if not np.isfinite(result.fun) or result.fun > objective(np.zeros(len(amps)))[0]+1.e-9:
            raise ValueError("Local optimization failed")
        delta = m @ result.x
    return delta*min(1., cap/max(1.e-16, max(abs(delta*penalty))))


def rms_offset(y, current):
    """Tangent estimate in nm used only to choose a trial objective increment."""
    w = current/current.sum()
    centered = y-w @ y
    v = centered[:, 2:]
    return -1.e9*(w @ (centered[:, :2]*v).sum(axis=1))/(w @ (v*v).sum(axis=1))


def calibrate(fit, amps, target=40.):
    """Shift only the series objective, matching the displacement of the RMS focus."""
    def estimate(offset):
        x = amps.copy()
        x[OL] += offset
        y = fit.trace(x, fit.index)
        return rms_offset(y, fit.current)

    origin = estimate(0.)
    plus = estimate(1.e-6)
    minus = estimate(-1.e-6)
    slope = .5*(plus-minus)
    if not .05 < slope < 1.:
        raise ValueError("Unexpected objective sensitivity")
    delta = 1.e-6*target/slope
    value = estimate(delta)
    delta *= target/(value-origin)
    moved = estimate(delta)
    if abs(moved-origin-target) > .001:
        raise ValueError("The objective adjustment failed to move the focus")
    shifted = amps.copy()
    shifted[OL] += delta
    return shifted, dict(target_nm=target, slope_nm_per_uA=slope, delta_A=delta,
                         original_nm=origin, shifted_nm=moved, achieved_nm=moved-origin)


def save_pair(out, profile, fit, amps, record):
    shifted, calibration = calibrate(fit, amps)
    out.mkdir(parents=True, exist_ok=True)
    for key, val in (("checkpoint",record), ("calibration",calibration), ("relay",recipe(profile,amps)),
                     ("shifted",recipe(profile,shifted))):
        with (out/(key+".json")).open("x",encoding="utf8") as f:
            json.dump(val, f, indent=2, allow_nan=False)
            f.write("\n")
    print(calibration, flush=True)


def search(fit, amps, stages, *, configure=None):
    """Repeat the staged local search, re-anchoring by a complete trace at each stage."""
    history = []
    for stage in stages:
        fit.anchor(amps)
        trace = []
        cfg = dict(stage["settings"])
        if configure is not None:
            configure(fit, cfg)
        fraction = cfg.pop("fraction", 1.)
        step = cfg.pop("step", None)
        for i in range(len(stage["accepted_A"])):
            state = fit.derivative(amps, symmetric_step=step)
            delta = direction(fit, amps, state, **cfg)*fraction
            for level in range(7):
                try:
                    candidate = restore(fit, amps, state, delta/(2**level))
                    subset, waist = fit.trace(candidate, fit.ids, with_waist=True)
                    y = fit.predict(subset)
                    rms = np.linalg.norm(terms(fit, y, state[1][:, :, :0])[0])
                    pole = c50(fit, y, state[1][:, :, :0], fit.trace.inner[-1, 0, 2])[0]
                    if 1390. < waist < 1515. and rms < .112 and abs(pole) < 45.e6*.030**5:
                        break
                except ValueError:
                    continue
            else:
                raise ValueError("Cannot restore local focus in the feasible relay range")
            amps = candidate
            trace.append(amps.tolist())
            print(stage["stage"], i+1, waist, flush=True)
        history.append(dict(stage, accepted_A=trace))
    return amps, history


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=PRIOR.parent/"normal_focus/checkpoint.json")
    parser.add_argument("--refit", action="store_true", help="Run the search instead of replaying the selected setting")
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    record = load_profile(args.checkpoint)
    if (record["schema"] != "normal-focus-v1" or record["controls"] != list(SCALES)
            or record["seed"] != 28197 or record["count"] != 65536
            or recipe(profile, np.asarray(record["start_A"])) != load_profile(PRIOR/"relay.json")):
        raise ValueError("Incompatible input for the Normal focus search")
    fit, _ = prepare(profile, args.gun_cache, seed=record["seed"], count=record["count"])
    if args.refit:
        amps, record["stages"] = search(fit, np.asarray(record["start_A"]), record["stages"])
    else:
        amps = np.array(record["stages"][-1]["accepted_A"][-1])
    amps[OL] += record["fine_ol_A"]
    save_pair(args.out, profile, fit, amps, record)


if __name__ == "__main__":
    main()
