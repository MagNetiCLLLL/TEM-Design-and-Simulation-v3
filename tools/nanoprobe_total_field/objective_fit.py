"""Refine the objective-gap target on the Large Angle training emission.

A shape step varies the four independent wall redistributions and the
15 series-compatible drives together. The subsequent wave refinement
holds that boundary fixed. Every saved proposal still needs an independent
full-column validation, including the gun, stops and column waists.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.illumination import read_lenses, restrict_aperture
from temsim.fem.large_angle_wave import reconstruct
from temsim.fem.objective_field import apply_target, continuation, specification
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.fem.threefold import ThreefoldMerit
from temsim.fem.window_study import WindowStudy
from temsim.paths import bundled_root

if __package__:
    from .cc_measure import _paraxial
    from .flux_fit import _angle, _refine, _settings, _with_pencils
    from .higher_order_fit import C3, OL, SCALES, UNITS, _relay, _sensitivity_basis
    from .large_angle_aperture import incident
else:
    from cc_measure import _paraxial
    from flux_fit import _angle, _refine, _settings, _with_pencils
    from higher_order_fit import C3, OL, SCALES, UNITS, _relay, _sensitivity_basis
    from large_angle_aperture import incident


WALL_MODES = np.eye(5)[[0, 1, 3, 4]]-np.eye(5)[2]
DRIVES = len(SCALES)
ROOT = bundled_root() / "docs/nanoprobe/data"


def _solve_change(rays, jac, w, merit, direction, dc, target, da, ridge, lock_c3):
    """One Gauss-Newton step with a signed Cc target and angular constraint."""
    xy = (rays-w @ rays)[:, :2]*1.e9
    flat = (jac[:, :2]*np.sqrt(w[:, None, None])).reshape(-1, len(dc))
    err, derivative = merit(xy, jac[:, :2])
    matrix = np.vstack([flat, derivative, 12.*dc, direction, ridge])
    residual = np.r_[(np.sqrt(w[:, None])*xy).ravel(), err, -12.*target, -da, np.zeros(len(ridge))]
    if lock_c3:
        matrix = np.vstack([matrix, np.eye(len(dc))[C3]*10.])
        residual = np.r_[residual, 0.]
    return np.linalg.lstsq(matrix, -residual, rcond=1.e-12)[0], flat, xy


def _shape_step(trace, cc, start, initial, factors, current, merit, goal, alpha, *, coils=False):
    """Advance towards a lower focal response. Remove nonlinear defocus with OL."""
    if not 0 < goal <= .032:
        raise ValueError("Use small positive Cc reductions of at most 0.032 mm per local step")
    w = current/current.sum()
    ids, basis, inverse = _sensitivity_basis(initial, factors, w, pupil_scale=merit.scale)
    scale = np.r_[list(SCALES.values()), np.full(7, 80.) if coils else np.full(4, .05)]
    scale[OL] = .08
    base = trace(start, np.arange(len(w)))
    ref = base[ids]
    h = 1.e-5
    sub = np.stack([(trace(start+v, ids)-ref)*UNITS/h for v in np.diag(scale*h)], axis=-1)
    jac = (basis @ (inverse @ sub.reshape(len(ids), -1))).reshape(len(w), 4, -1)
    jac -= np.einsum("i,ijk->jk", w, jac)
    dc = np.array([(cc(start+v)-cc(start-v))/.002 for v in np.diag(scale*.001)])
    origin = cc(start)
    q, direction = _angle(base, jac, w)
    relay_penalty = [.003]*8+[.00012]+[.0024]*5+[.00072]
    if coils:
        ridge = .8*np.diag(relay_penalty+[.00012]*7)
    else:
        ridge = np.diag(relay_penalty+[.0012]*4)
        extra = np.zeros(len(scale))
        extra[-4:] = .00005*np.array([1., -1., 1., -1.])
        ridge = np.vstack([ridge, extra])
    for lock in (False, True):
        step, flat, xy = _solve_change(base, jac, w, merit, direction, dc, -goal, alpha-q, ridge, lock)
        if start[C3]+step[C3]*scale[C3] >= -4.996:
            break
    target = xy+jac[:, :2] @ step
    matrix = np.vstack([flat, 12.*dc, direction, 20.*ridge])
    x = start+scale*step
    # This subset is used only to remove common defocus in the trial step.
    # Acceptance and the final training wave use all transmitted electrons.
    probe = ids[:24]
    shift = np.eye(len(x))[OL]*1.e-6
    for j in range(8):
        for _ in range(4):
            data = trace(x, probe)[:, :2]
            axis = trace(x+shift, probe)[:, :2]-data
            axis -= axis.mean(axis=0)
            trim = 1.e-6*np.sum(axis*(data-target[probe]*1.e-9))/np.sum(axis**2)
            x[OL] -= trim
            if abs(trim) < 1.e-9:
                break
        if j == 7:
            break
        states = base+basis @ (inverse @ (trace(x, ids)-ref))
        delta = (states-w @ states)[:, :2]*1.e9-target
        error = np.r_[(delta*np.sqrt(w[:, None])).ravel(), 12.*(cc(x)-origin-dc @ step),
                      _angle(states, jac, w)[0]-q-direction @ step, np.zeros(len(ridge))]
        if np.linalg.norm(error) < .00016:
            break
        x -= scale*np.linalg.lstsq(matrix, error, rcond=1.e-12)[0]
    return x


def fit(profile, cache, *, shape_step=None, starting_plan=None, alpha=35., checkpoint=None):
    old = load_profile(ROOT / "large_angle_flux/proposal.json")
    cfg = load_profile(checkpoint or ROOT / "large_angle_objective/checkpoint.json")
    if cfg["baseline_field_sha256"] != old["field_sha256"] or cfg["schema"] != "objective-wave-step-v1":
        raise ValueError("The fixed-aperture baseline has changed")
    if starting_plan is not None:
        origin = load_profile(starting_plan)
        if origin.get("objective_field", {}).get("schema") == "objective-coil-fem-v1":
            raise ValueError("Use objective_coil_fit for a coil FEM proposal")
        trial_fields(profile, origin)
        if (origin["mode"] != old["mode"] or origin["geometry"] != "installed"
                or origin.get("split") is not None or origin.get("round_only")
                or any(origin[k] != old[k] for k in ("c1_diameter_um", "foil_diameter_um"))
                or any(origin["lenses_A"][k] != old["lenses_A"][k] for k in ("C1", "C2"))):
            raise ValueError("The design requires full fields with fixed condenser drives and stops")
        amp = origin["current_A"]
        spec = origin.get("objective_field", specification(np.zeros(5)))
    else:
        amp = _settings(old["current_A"], np.array([cfg["starting_A"][k] for k in SCALES]))
        spec = cfg["objective_field"]
    trial_fields(profile, old)
    count, seed = cfg["count"], cfg["seed"]
    mesh, table, rays, _ = incident(profile, cache, count, seed, old["c1_diameter_um"])
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, old["foil_diameter_um"])
    study = WindowStudy(profile, table)
    trial = apply_target(study, study.compose(amp), spec)
    augmented, shape = _with_pencils(rays, mesh["z"][0])
    modes = () if shape_step is None else WALL_MODES
    trace, initial, factors, current, _, energies = _relay(
        mesh, table, study, trial, augmented, amp, objective_modes=modes)
    n = len(current)-int(np.prod(shape[:-1]))
    if n <= 0 or np.any(current[n:] != 0.) or np.any(current[:n] <= 0.):
        raise ValueError("Separate the zero-current pencils from the training emission")
    initial, factors, current, energies = [value[:n] for value in (initial, factors, current, energies)]
    probes = np.arange(n, n+int(np.prod(shape[:-1])))
    start = np.r_[[next(v for k, v in amp.items() if k.partition("/")[0] == key)
                   for key in SCALES], np.zeros(len(modes))]
    def cc(x):
        return _paraxial(trace(x, probes).reshape(shape), .25)["cc_mm"]

    def axial(table):
        end = mesh["z"][-1]
        original = CubicSpline(table["z_m"], table["winding_only_T"][:, 0, 0, 2])(end)
        return float(original+continuation([end*1.e3], [0.], table["objective_field"]["wall_delta_T"])[1][0, 0])

    if shape_step is not None:
        merit = ThreefoldMerit(initial, energies, current, threefold_weight=2., energy_weight=1.6)
        x = _shape_step(trace, cc, start, initial, factors, current, merit, shape_step, alpha)
        spec = specification(spec["wall_delta_T"]+x[DRIVES:] @ WALL_MODES)
    else:
        merit = ThreefoldMerit(initial, energies, current, threefold_weight=cfg["threefold_weight"],
                               energy_weight=cfg["energy_weight"])
        local = dict(cfg, cc_target_mm=cc(start)+cfg["cc_change_mm"])
        x, _, _ = _refine(trace, cc, start, initial, factors, current, energies, axial(trial), merit, local)

    settings = _settings(old["current_A"], x[:DRIVES])
    final = apply_target(study, study.compose(settings), spec)
    updated = dict(old, seed=seed, count=count, current_A=settings, lenses_A=read_lenses(settings),
                   objective_field=spec, field_sha256=str(final["field_sha"]),
                   cc_correction=cfg["cc_correction"])

    def measure(vector, field):
        end = trace(vector, np.arange(n))
        data = dict(entrance=initial, energy_eV=energies, current_uA=current, end=end,
                    axial_field_T=axial(field))
        wave, _ = reconstruct(data)
        return dict(cc_mm=cc(vector), field_sha256=str(field["field_sha"]),
                    geometric=merit.measure(end), wave={k: wave[k] for k in (
                        "d50_nm", "d95_nm", "alpha95_mrad", "third_harmonic_fraction",
                        "outside_05_fraction", "outside_10_fraction", "sample_pA", "warnings")})

    before, after = measure(start, trial), measure(x, final)
    if not np.isclose(before["wave"]["sample_pA"], after["wave"]["sample_pA"], rtol=1.e-11, atol=0.):
        raise ValueError("The training currents differ")
    return updated, dict(schema="objective-gap-training-v1", count=count, seed=seed, arrivals=n,
                         shape_step_mm=shape_step, before=before, after=after)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--start", type=Path, help="Alternate full-field proposal for a local step")
    parser.add_argument("--shape-step", type=float, help="Desired local reduction in Cc (mm), up to 0.032")
    parser.add_argument("--alpha", type=float, default=35., help="Mechanical semiangle target for a shape step")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    limit_worker()
    proposal, report = fit(load_profile(default_fem_profile()), args.gun_cache,
                           starting_plan=args.start, checkpoint=args.checkpoint,
                           shape_step=args.shape_step, alpha=args.alpha)
    args.output.mkdir(parents=True)
    for name, data in (("proposal", proposal), ("training", report)):
        with (args.output / (name+".json")).open("x", encoding="utf8") as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
    print(report, flush=True)


if __name__ == "__main__":
    main()
