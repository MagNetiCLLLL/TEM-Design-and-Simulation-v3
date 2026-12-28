"""Fit the downstream Normal relay for a dual-gap condenser using paired gun exits.

The selected relay was fitted at --c1 -7.263736083486915 --c2 -1.1 with
--branch target --pairs 4096 --bins 6 --steps 1 on seed 1249 and 100000
launches. Pass a new output folder and --gun-cache pointing to a compatible
gun cache or a new file. The cache is checked against the source and field.

Each drives-i.json contains the training pair and the 16 downstream drives.
The final full-beam comparison held the relay from drives-1.json fixed and
changed only current_A to C1=-7.274667023878649 and C2=-1.01. Do not refit
at this second pair to reproduce the selected relay. Training diagnostics
are for ranking only. Verify current, crossovers and the final probe using
fresh full transport and independent wave reconstruction.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.cpu_resources import numerical_job
from temsim.fem.illumination import compose_field, set_lenses
from temsim.fem.normal_default import configured_currents
from temsim.fem.split_condenser import SplitCondenser

if __package__:
    from . import normal_fit as nf
else:
    import normal_fit as nf


def pencil_scan(profile, c1, c2, candidates):
    """Vary C2 and solve C1 on the same paraxial conjugate branch at the foil."""
    from scipy.optimize import brentq
    from temsim.fem.illumination import Condenser, _pencil
    from temsim.fem.lens_scan_fields import load_bore_table

    table = load_bore_table(profile, "column")
    study = nf.WindowStudy(profile, table)
    split = SplitCondenser(profile, table, pitch_mm=.5, return_plate=True)
    model = Condenser(study, table, split, 71., energy_ev=300000., foil_mm=765.,
                      surface_mm=profile["specimen_upper_surface_z_mm"], radius_mm=.05)

    def at_foil(a, b):
        return _pencil(model.z[:model.foil+1], model.strength[:model.foil, :2],
                       np.array([a, b], float), model.start)[-1]

    ref, slope = at_foil(c1, c2)
    if abs(ref) < 1.e-9:
        raise ValueError("The reference pencil crosses the axis at the foil")
    rows = []
    for second in candidates:
        def error(first):
            height, direction = at_foil(first, second)
            return direction-height*slope/ref

        first = brentq(error, -8., -6.8)
        state = at_foil(first, second)
        if state[0]*ref <= 0.:
            raise ValueError("The selected solution changed the conjugate branch")
        rows.append(dict(C1=first, C2=second, total_pencil=state.tolist(),
                         paraxial_gain=(ref/state[0])**2))
    return rows


def select_pairs(entering, pairs):
    """Select intact pairs across the launch sequence, independent of energy."""
    size = len(entering) // 2
    if len(entering) % 2 or np.any((entering[::2] ^ 1) != entering[1::2]):
        raise ValueError("Require antipodal gun-exit pairs")
    if not 0 < pairs <= size:
        raise ValueError("Invalid training subset")
    starts = 2 * np.random.default_rng(1249).choice(size, pairs, replace=False)
    return np.column_stack((starts, starts+1)).ravel()


def prepare(profile, args, *, initial=None):
    """Build the paired training relay from a supplied or default excitation."""
    mesh, table, exits, entering, current, parents = nf.prepare_population(
        profile, angular=True, count=args.count, seed=args.seed, gun_cache=args.gun_cache, record_gun=True)
    ids = select_pairs(entering, args.pairs)
    study = nf.WindowStudy(profile, table)
    settings = set_lenses(configured_currents(profile) if initial is None else initial,
                          dict(C1=args.c1, C2=args.c2))
    field = compose_field(study, settings, SplitCondenser(profile, table, pitch_mm=.5, return_plate=True))
    print("Tracing condenser section", flush=True)
    rays = exits[ids], entering[ids], current, parents
    trace, _, factors, weights, _, _ = nf._relay(
        mesh, table, study, field, rays, settings, inner_solver=nf.InnerFit)
    trace.obs = np.searchsorted(trace.z, [1.448, 1.451, trace.z[-1]])
    fit = nf.Fit(trace, factors, weights)
    fit.scale = nf.SCALE.copy()
    return fit


def evaluate(fit, amps, bins):
    fit.anchor(amps)
    stats = fit.measure(amps, fit.base, pixels=480, pitch=.0128, bins=bins)
    rows = nf.terms(fit, fit.base, np.empty((len(fit.base), 2, 0)))
    stats["sixfold_nm"] = float(np.linalg.norm(rows[3][:, 0]))
    # Do not extrapolate this small training cohort to a full beam current.
    train_pA = stats.pop("sample_pA")
    stats["rays"] = len(fit.current)
    stats["peak_density_nm2"] = {str(r): stats.pop(f"peak_{r}")/train_pA for r in (.5, 1.)}
    return stats


def target_cost(axis, *, core_weight=.38, outer_weight=1.35):
    """Center smooth cuts on the B probe's half and 95% encircled-current radii."""
    from scipy.special import expit

    r = np.hypot(axis[:, None], axis)
    radial = sum(a*expit((r-cut)/width) for a, cut, width in (
        (core_weight, .076, .009), (outer_weight, .405, .022), (.32, .25, .015),
        (1.15, .50, .020), (2.5, .75, .024), (9., 1., .025)))
    angular = nf.image_cost(axis, [0.]*6 + [.055, .055, .001, .008, .08])

    def score(image):
        value, slope = angular(image)
        return value + np.sum(image*radial), slope + radial
    return score


def halo_cost(axis, base_image, *, core_weight, outer_weight):
    """Add continuous outer-disk integrals and subpixel lobes beyond 1 nm."""
    if __package__:
        from . import normal_halo_fit as halo
    else:
        import normal_halo_fit as halo

    center = base_image.sum(0) @ axis, base_image.sum(1) @ axis
    gradients = halo.disk_gradients(len(axis), *center)
    gradients[:4] = 0.
    peaks = halo.peak_operators(base_image, *center)
    tail = halo.merit(gradients, peaks, core=0., tail=.65, peak=2.)
    core = target_cost(axis, core_weight=core_weight, outer_weight=outer_weight)

    def score(image):
        central, dc = core(image)
        outer, do = tail(image)
        return central + outer, dc + do
    return score


# Target semiangle, core and 95% cuts, then the four geometric blocks
# (full polynomial, orders 5–9, and the threefold and sixfold projections).
_SEARCH = {
    "target": (29.15, .38, 1.35, (1.2, 3., 3., 1.)),
    "halo": (29.62, .38, 1.35, (1.2, 3., 3., 1.)),
    "peak": (30.4, 1.2, 1.35, (1.2, 3., 3., 1.)),
    "compact": (29.85, .71, 5.4, (1.8, 6., 4., 2.5)),
}


def target_step(fit, amps, state, bins, *, branch):
    """Fit full-bandwidth energy channels with geometric phase derivatives only."""
    from scipy.optimize import minimize
    if __package__:
        from .sixfold_search import TrialPupil
    else:
        from sixfold_search import TrialPupil

    y, jac, _, _ = state
    angle, da = nf._angle(y, jac, fit.weights)
    flat = (jac[:, :2]*np.sqrt(fit.weights[:, None, None])).reshape(-1, len(amps))
    ridge = np.diag([1.]*8 + [.04] + [1.]*6)
    target, core, outer, orders = _SEARCH[branch]
    geom = np.vstack([np.sqrt(g)*rows for g, rows in zip(orders, nf.terms(fit, y, jac))])
    rows = np.vstack([geom[:, 1:], .009*ridge, .35*flat, .27*da])
    halo = branch != "target"
    offset = np.r_[geom[:, 0], np.zeros(len(ridge)+len(flat)), .27*(angle-target)]
    mix = np.linalg.inv(np.linalg.qr(np.vstack([rows, 2*flat]), mode="r"))
    model = rows @ mix
    trial = TrialPupil(fit, bins, pixels=400 if halo else 320, width=6.144 if halo else 4.608, measured=True)
    fit.trace(amps, fit.ids[:1])
    adjoint = trial.model(y, fit.trace.inner[-1, 0, 2], jac[:, :2] @ mix, geometric_only=True)
    if halo:
        cost = halo_cost(trial.x, adjoint(np.zeros(len(amps))), core_weight=core, outer_weight=outer)
    else:
        cost = target_cost(trial.x, core_weight=core, outer_weight=outer)

    def combined(x):
        value, slope = adjoint(x, cost)
        error = model @ x + offset
        return value + error @ error, slope + 2*error @ model

    initial = np.zeros(len(amps))
    result = minimize(combined, initial, jac=True, method="BFGS", tol=1.e-6, options=dict(maxiter=22))
    if not np.isfinite(result.fun) or result.fun > combined(initial)[0]:
        raise ValueError("No descent in the dual-gap wave model")
    delta = mix @ result.x
    return delta * min(1., .9/max(1.e-16, np.max(np.abs(ridge @ delta))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path)
    parser.add_argument("--match-c2", type=float, nargs="+",
                        help="Only compute candidate pairs matching the supplied C1/C2 foil conjugate")
    parser.add_argument("--count", type=int, default=100000)
    parser.add_argument("--seed", type=int, default=1249)
    parser.add_argument("--pairs", type=int, default=4096)
    parser.add_argument("--bins", type=int, default=6)
    parser.add_argument("--c1", type=float, required=True)
    parser.add_argument("--c2", type=float, required=True)
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--branch", choices=tuple(_SEARCH), default="target")
    args = parser.parse_args()
    if args.match_c2 is None and args.gun_cache is None:
        parser.error("The downstream fit needs --gun-cache")
    if args.output.exists() and any(args.output.iterdir()):
        parser.error("Choose an empty output directory")
    if not 1 <= args.bins <= 128 or args.steps < 0:
        parser.error("Invalid training energy bin or step count")
    args.output.mkdir(parents=True, exist_ok=True)
    with numerical_job(1):
        profile = nf.load_profile(nf.default_fem_profile())
        if args.match_c2 is not None:
            rows = pencil_scan(profile, args.c1, args.c2, args.match_c2)
            (args.output / "pencil.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
            return
        fit = prepare(profile, args)
        search(profile, fit, args)


def configuration(profile, c1, c2, amps):
    """Package the paired condenser and series-constrained relay for validation."""
    return dict(schema="c12-dual-gap-v1", current_A=dict(C1=c1, C2=c2),
                relay_current_A=nf.recipe(profile, amps)["current_A"])


def search(profile, fit, args):
    print("Training rays", len(fit.current), flush=True)
    amps = fit.trace.start.copy()
    for i in range(args.steps+1):
        stats = evaluate(fit, amps, args.bins)
        plan = configuration(profile, args.c1, args.c2, amps)
        (args.output / f"drives-{i}.json").write_text(json.dumps(plan, indent=2), encoding="utf-8")
        record = dict(iteration=i, settings=vars(args), training_only=stats,
                      controls=list(nf.SCALES), amps=amps.tolist(), relay=plan["relay_current_A"])
        (args.output / f"candidate-{i}.json").write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
        print(i, stats, flush=True)
        if i == args.steps:
            break
        state = fit.derivative(amps, symmetric_step=1.e-5)
        delta = target_step(fit, amps, state, args.bins, branch=args.branch)
        print("Predicted step", delta, flush=True)
        amps = nf.restore(fit, amps, state, delta)


if __name__ == "__main__":
    main()
