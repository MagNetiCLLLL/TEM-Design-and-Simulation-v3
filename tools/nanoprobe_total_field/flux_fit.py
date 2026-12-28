"""Repeat the last adjoint step of the current-preserving Large Angle FEM fit.

The optimized settings are candidates until replayed from the tip. The
checkpoint also contains the accepted joint winding vector and OL trim
for a deterministic reconstruction independent of optimizer rounding.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize

from temsim.fem.illumination import effective_source_mm, read_lenses, restrict_aperture
from temsim.fem.large_angle_wave import reconstruct
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.fem.threefold import ThreefoldMerit
from temsim.fem.window_study import WindowStudy
from temsim.paths import bundled_root
from temsim.physics.beam_statistics import _weighted_quantile
from temsim.physics.fei_tip_transport import REST_EV

if __package__:
    from .cc_measure import ENERGY_EV, _paraxial, _pencil
    from .flux_wave import local_merit
    from .higher_order_fit import OL, SCALES, UNITS, _relay, _sensitivity_basis
    from .large_angle_aperture import incident
else:
    from cc_measure import ENERGY_EV, _paraxial, _pencil
    from flux_wave import local_merit
    from higher_order_fit import OL, SCALES, UNITS, _relay, _sensitivity_basis
    from large_angle_aperture import incident


def _mix(start, joint, fraction, trim):
    if not 0. <= fraction <= 1. or not np.isfinite(trim):
        raise ValueError("Invalid interpolation or objective trim")
    amps = (1.-fraction)*start+fraction*joint
    amps[OL] += trim
    return amps


def _settings(reference, vector):
    if vector.shape != (len(SCALES),) or not np.isfinite(vector).all():
        raise ValueError("Incomplete winding vector")
    updates = dict(zip(SCALES, vector.tolist()))
    return {key: updates.get(key.partition("/")[0], value) for key, value in reference.items()}


def _with_pencils(rays, gun_z):
    """Add zero-current chromatic test rays to reuse the exact field interpolation."""
    exits, entering, weights, parents = rays
    pencil = _pencil(gun_z-.001*effective_source_mm(exits))
    # Arrange opposite azimuths in pairs, in the same order at every energy.
    pencil = pencil[:, [0, 4, 1, 5, 2, 6, 3, 7]]
    xy = np.tile(pencil.reshape(-1, 4), (5, 1))
    energy = ENERGY_EV+np.repeat([-.25, -.125, 0., .125, .25], len(xy)//5)
    direction = np.column_stack([xy[:, 2:], np.ones(len(xy))])
    momentum = np.sqrt(energy*(energy+2.*REST_EV))/REST_EV
    extra = np.zeros((len(xy), exits.shape[1]))
    extra[:, :2] = xy[:, :2]
    extra[:, 2] = gun_z
    extra[:, 3:6] = direction*(momentum/np.linalg.norm(direction, axis=1))[:, None]
    ids = len(weights)+np.arange(len(xy))
    return ((np.vstack([exits, extra]), np.r_[entering, ids],
             np.r_[weights, np.zeros(len(ids))], np.r_[parents, ids//2]), (5, *pencil.shape))


def _angle(ray, jac, weights):
    slopes = ray[:, 2:]*1.e3
    slopes -= weights @ slopes
    length = np.linalg.norm(slopes, axis=1)
    angles = np.arctan(length*.001)*1000.
    q = _weighted_quantile(angles, weights, .95)
    edge = weights*np.exp(-((angles-q)/.65)**2)
    edge /= edge.sum()
    normal = slopes/np.maximum(length, 1.e-20)[:, None]
    return q, np.einsum("i,ij,ijk->k", edge, normal, jac[:, 2:])


def _tangent(matrix, derivative, change):
    """Whiten the merit and eliminate the signed focal-response equality."""
    transform = np.linalg.inv(np.linalg.cholesky(matrix).T)
    normal = derivative @ transform
    if normal @ normal < 1.e-18:
        raise ValueError("Cc is insensitive to the active drives")
    bias = transform @ normal*(change/(normal @ normal))
    tangent = transform @ np.linalg.qr(normal[:, None], mode="complete")[0][:, 1:]
    return bias, tangent


def _refine(trace, cc, start, initial, factors, weights, energy, bz, merit, cfg):
    w = weights/weights.sum()
    ids, basis, inverse = _sensitivity_basis(initial, factors, w, pupil_scale=merit.scale)
    scale = np.array(list(SCALES.values()))
    base = trace(start, np.arange(len(w)))
    ref = base[ids]

    def predict(amps):
        return base+basis @ (inverse @ (trace(amps, ids)-ref))

    # The origin stays fixed during each local step. Remove common translation.
    h = .00004
    response = np.stack([(trace(start+v, ids)-ref)*UNITS/h for v in np.diag(scale*h)], axis=-1)
    jac = (basis @ (inverse @ response.reshape(len(ids), -1))).reshape(len(w), 4, -1)
    jac -= np.einsum("i,ijk->jk", w, jac)
    dc = np.array([(cc(start+v)-cc(start-v))/.02 for v in np.diag(scale*.01)])
    q, da = _angle(base, jac, w)
    wave = local_merit(initial, energy, w, bz, base, jac[:, :2], cfg)
    xy = (base-w @ base)[:, :2]*1.e9
    error, derivative = merit(xy, jac[:, :2])
    flat = (jac[:, :2]*np.sqrt(w[:, None, None])).reshape(-1, len(start))
    gram = flat.T @ flat
    ridge = np.diag(cfg["ridge"])
    trust = ridge**2+cfg["trust"]*gram
    metric = 8.*gram+trust+.5*np.outer(da, da)+derivative.T @ derivative
    goal = cfg["cc_target_mm"]
    bias, transform = _tangent(metric, dc, goal-cc(start))

    def cost(x):
        step = bias+transform @ x
        value, grad = wave(step)
        drift = q+da @ step-cfg["alpha_target_mrad"]
        residual = error+derivative @ step
        value += step @ trust @ step+residual @ residual+.12*drift**2
        grad += 2.*(trust @ step+derivative.T @ residual)+.24*drift*da
        return value, grad @ transform

    origin = np.zeros(transform.shape[1])
    fit = minimize(cost, origin, jac=True, method="BFGS", tol=2.e-6, options=dict(maxiter=36))
    if not np.isfinite(fit.fun) or fit.fun > cost(origin)[0]+1.e-10:
        raise ValueError("The wave optimization failed to descend")
    step = bias+transform @ fit.x
    target = xy+jac[:, :2] @ step
    joint = start+scale*step
    matrix = np.vstack([flat, .5*da, 5.*dc, .25*ridge])
    for _ in range(6):
        ray = predict(joint)
        delta = (ray-w @ ray)[:, :2]*1.e9-target
        angle = _angle(ray, jac, w)[0]
        rhs = np.r_[(delta*np.sqrt(w[:, None])).ravel(), .5*(angle-q-da @ step),
                    5.*(cc(joint)-goal), np.zeros_like(start)]
        if np.linalg.norm(rhs) < 1.e-5:
            break
        joint -= scale*np.linalg.lstsq(matrix, rhs, rcond=1.e-10)[0]

    # Restore focus with an actual series objective current after damping.
    fraction = cfg["mix_fraction"]
    target = (1.-fraction)*base+fraction*predict(joint)
    mixed = _mix(start, joint, fraction, 0.)
    ray = predict(mixed)
    axis = (predict(mixed+np.eye(len(start))[OL]*1.e-6)-ray)[:, :2]
    trim = 1.e-6*(w @ np.sum((target-ray)[:, :2]*axis, axis=1))/(w @ np.sum(axis**2, axis=1))
    return _mix(start, joint, fraction, trim), joint, trim


def fit(profile, cache, *, rebuild=False):
    data = bundled_root() / "docs/nanoprobe/data"
    old = load_profile(data / "large_angle_cc/proposal.json")
    cfg = load_profile(data / "large_angle_flux/checkpoint.json")
    if (cfg["schema"] != "large-angle-flux-checkpoint-v1" or cfg["baseline_field_sha256"] != old["field_sha256"]
            or cfg["starting_A"].keys() != SCALES.keys() or cfg["joint_A"].keys() != SCALES.keys()
            or cfg["diameter_um"] != old["foil_diameter_um"] or cfg["c1_diameter_um"] != old["c1_diameter_um"]
            or old["geometry"] != "installed" or profile["refinement"]["magnetic"]["material_model"] != "linear"):
        raise ValueError("Require the installed linear Cc setting, source and unchanged apertures")
    reference, diameter = trial_fields(profile, old)
    mesh, table, rays, _ = incident(profile, cache, cfg["count"], cfg["seed"], cfg["c1_diameter_um"])
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, diameter)
    study = WindowStudy(profile, table)
    augmented, shape = _with_pencils(rays, mesh["z"][0])
    trace, initial, factors, current, _, energies = _relay(
        mesh, table, study, reference, augmented, old["current_A"])
    n = len(current)-int(np.prod(shape[:-1]))
    if n <= 0 or np.any(current[n:] != 0.) or np.any(current[:n] <= 0.):
        raise ValueError("Chromatic probes must be separate from the transmitted electron current")
    ids = np.arange(n)
    probes = np.arange(n, len(current))
    initial, factors, current, energies = [value[:n] for value in (initial, factors, current, energies)]

    def cc(amps):
        return _paraxial(trace(amps, probes).reshape(shape), .25)["cc_mm"]

    def field(amps):
        return study.compose(_settings(old["current_A"], amps))

    def axial(amps):
        table = field(amps)
        return float(CubicSpline(table["z_m"], table["polar_field_T"][:, 0, 0, 2])(mesh["z"][-1]))

    start = np.array([cfg["starting_A"][k] for k in SCALES])
    nominal = np.array([next(v for k, v in old["current_A"].items() if k.partition("/")[0] == group)
                        for group in SCALES])
    merit = ThreefoldMerit(initial, energies, current, threefold_weight=cfg["threefold_weight"],
                           energy_weight=cfg["energy_weight"])
    if rebuild:
        joint = np.array([cfg["joint_A"][k] for k in SCALES])
        trim = cfg["objective_trim_A"]
        amps = _mix(start, joint, cfg["mix_fraction"], trim)
    else:
        amps, joint, trim = _refine(trace, cc, start, initial, factors, current, energies, axial(start), merit, cfg)
    print("Training sample", n, "arrivals at", current.sum()*1.e6, "pA", flush=True)

    def evaluate(vector):
        end = trace(vector, ids)
        data = dict(entrance=initial, energy_eV=energies, current_uA=current, end=end, axial_field_T=axial(vector))
        wave = reconstruct(data)[0]
        row = dict(cc_mm=cc(vector), field_sha256=str(field(vector)["field_sha"]),
                   geometric=merit.measure(end), wave={key: wave[key] for key in (
                       "d50_nm", "d95_nm", "alpha95_mrad", "sample_pA", "third_harmonic_fraction",
                       "outside_05_fraction", "outside_05_peak_ratio", "warnings")})
        print(row, flush=True)
        return row

    before, after = evaluate(nominal), evaluate(amps)
    if (abs(after["cc_mm"]) >= abs(before["cc_mm"]) or abs(after["wave"]["alpha95_mrad"]-35.) > 1.
            or not np.isclose(before["wave"]["sample_pA"], after["wave"]["sample_pA"], rtol=1.e-10, atol=0.)):
        raise ValueError("No current-preserving decrease in Cc within the angular band")
    return dict(schema="large-angle-flux-training-v1", rebuilt=rebuild, count=cfg["count"], seed=cfg["seed"],
                arrivals=n, joint_A=dict(zip(SCALES, joint.tolist())), objective_trim_A=float(trim),
                current_A=_settings(old["current_A"], amps), before=before, after=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--rebuild", action="store_true", help="Use the recorded joint step and objective trim")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report path")
    limit_worker()
    result = fit(load_profile(default_fem_profile()), args.gun_cache, rebuild=args.rebuild)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, allow_nan=False, indent=2)
        out.write("\n")


if __name__ == "__main__":
    main()
