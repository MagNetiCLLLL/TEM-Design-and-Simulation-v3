"""Refine a dual-gap relay against encircled-current and half-height cuts.

Use this local search only to propose downstream currents. Re-trace each
shortlist through the full field, including the independent C1/C2 pair.
The training set is drawn from 100000 launches (seed 1249), independently
of energy. With --steps beam1 use the unmodified B drive JSON as --start,
3072 pairs, and eight energy bins. The small training cohort estimates
outer fractions at fixed throughput. Validate absolute currents, widths
and angles separately on the full beam before selecting a working point.

With --pupil DIR --steps mix2, read the unrotated Normal transport in
DIR (result.json and landings.npz) for this exact --start and --gun-cache.
Use the full pupil in one 16-channel adjoint step and the paired cohort
for its geometric derivatives. An optional --c2 changes only the exported
final pair, matching the starting paraxial conjugate at the foil. All
training diagnostics still refer to the original condenser currents.

Finite differences and the bounded local solve can amplify rounding
differences. To reproduce a selected beam use normal_transport.py with
the frozen configs/physics/dual_gap.json and --dual-gap, --count 100000
and --seed 1249. Running this search generates a new candidate.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize
from scipy.signal import resample
from scipy.special import j0, j1

from temsim.cpu_resources import numerical_job
from temsim.fem.illumination import read_lenses
from temsim.fem.normal_default import COUNT, SEED, check_dual_gap, dual_gap_drives
from temsim.fem import large_angle_wave as wave

if __package__:
    from . import dual_gap_fit as dg
    from . import normal_halo_fit as halo
    from . import normal_wave as nw
    from .sixfold_search import TrialPupil
else:
    import dual_gap_fit as dg
    import normal_halo_fit as halo
    import normal_wave as nw
    from sixfold_search import TrialPupil

nf = dg.nf
WIDTH = 6.144


def operators(image, axis, *, half_current=.0775, containment=.392, half_height=.0248):
    """Fourier integrals on centroid disks and a peak-centred half-height ring."""
    n = len(axis)
    cx, cy = image.sum(0) @ axis, image.sum(1) @ axis
    q = np.fft.fftfreq(n, WIDTH/n)
    u = 2*np.pi*np.hypot(q, q[:, None])
    phase = np.exp(2j*np.pi*(cx*q+cy*q[:, None]))
    rows = []
    for radius in (half_current, containment, .50, .75, 1., 1.25, 1.5, 2.):
        weight = 2*j1(u*radius)/np.maximum(u*radius, 1.e-30)
        weight[0, 0] = 1.
        rows.append(-np.fft.fftshift(np.fft.fft2(phase*weight).real)*np.pi*radius**2/WIDTH**2)
    # Freeze the optical centre within this step. This is a proxy for the
    # median width, which is measured separately on the propagated image.
    fine = resample(resample(image, 1536, axis=0), 1536, axis=1)
    y, x = (np.asarray(np.unravel_index(fine.argmax(), fine.shape))-768)*WIDTH/1536
    peak = np.exp(2j*np.pi*(x*q+y*q[:, None]))
    rows.append(np.fft.fftshift(np.fft.fft2(peak*(j0(u*half_height)-.5)).real)/WIDTH**2)
    return np.asarray(rows), halo.peak_operators(image, cx, cy)


def cost(data, weights):
    """Smooth maximum of the brightest remote lobes plus linear disk losses."""
    cuts, (a, b) = data
    profile = np.einsum("i,ijk->jk", weights[:-1], cuts)
    def loss(image):
        peak = (b @ image*a).sum(axis=1)
        height = np.linalg.norm(peak, ord=32)
        # For nearly empty outer rings the 32nd powers can underflow
        # even when every individual interpolation is well resolved.
        if height == 0. and np.any(peak):
            scale = np.max(np.abs(peak))
            height = scale*np.linalg.norm(peak/scale, ord=32)
        coeff = weights[-1]*(peak/max(height, 1.e-30))**31
        return (profile*image).sum()+weights[-1]*height, profile+b.T @ (coeff[:, None]*a)
    return loss


# Per branch: target semiangle in mrad, four geometric penalties (all
# orders, orders 5-9, threefold, sixfold), wave weights for eight outer
# fractions (the first two at the starting D50 and D95 radii), half-height
# ring and remote peak, and a step cap in scaled current coordinates.
SEARCH = {
    "outer": (30.52, [1.2, 4., 2., 1.], [.56, 4., 3., 4., 100., 10., 15., 10., .0005, 2.], 1.7),
    "orders": (30.25, [1., 14., 2., 4.], [.75, 8., 5., 4., 75., 10., 10., 10., .001, 3.], 1.5),
    "core": (29.4, [2., 12., 5., 3.], [1.95, 3., 2., 3., 135., 10., 15., 10., .002, 1.6], 1.5),
    "high": (30.15, [1., 8., 2., 2.], [2.1, 3.6, 2.5, 3., 85., 10., 16., 10., .003, 2.1], 1.6),
    "beam1": (29.98, [1., 35., 2., 7.], [1.6, 7., 3., 3., 75., 10., 15., 10., .003, 2.], 4.),
    "beam2": (30.3, [1., 75., 3., 8.], [2., 9., 4., 3., 70., 10., 15., 10., .004, 2.], 7.),
    "beam4": (30.15, [1., 24., 8., 4.], [1.65, 10., 5., 3., 85., 10., 15., 10., .006, 3.], 5.5),
    "beam5": (29.9, [1., 25., 5., 5.], [1.9, 8., 4., 3., 110., 10., 15., 10., .005, 2.], 5.),
    "beam8": (30.25, [1., 35., 4., 7.], [2., 9., 4., 3., 115., 10., 15., 10., .005, 3.], 5.25),
    "beam10": (30.15, [1., 40., 5., 7.], [1.95, 12., 4., 3., 125., 10., 15., 10., .006, 2.], 5.5),
    "beam15": (30., [1., 41., 8., 5.], [2.35, 10.2, 3., 1., 175., 10., 30., 10., .008, 4.], 5.4),
    "tight1": (29.67, [1., 9., 14., 3.], [1.15, 12., 3., 4., 110., 10., 14., 10., .003, 2.], 2.),
}


def propose(fit, amps, state, bins, branch):
    """Local FFT adjoint with the energy derivatives held constant."""
    y, jac, _, _ = state
    angle, da = nf._angle(y, jac, fit.weights)
    flat = (jac[:, :2]*np.sqrt(fit.weights[:, None, None])).reshape(-1, len(amps))
    ridge = np.diag([1.]*8 + [.04] + [1.]*6)
    target, orders, weights, cap = SEARCH[branch]
    geom = np.vstack([np.sqrt(g)*rows for g, rows in zip(orders, nf.terms(fit, y, jac))])
    angle_weight = .8 if branch.startswith(("beam", "tight")) else .31
    rows = np.vstack([geom[:, 1:], .008*ridge, .32*flat, angle_weight*da])
    offset = np.r_[geom[:, 0], np.zeros(len(ridge)+len(flat)), angle_weight*(angle-target)]
    mix = np.linalg.inv(np.linalg.qr(np.vstack([rows, 2*flat]), mode="r"))
    model = rows @ mix
    trial = TrialPupil(fit, bins, pixels=400, width=WIDTH, measured=True)
    fit.trace(amps, fit.ids[:1])
    adjoint = trial.model(y, fit.trace.inner[-1, 0, 2], jac[:, :2] @ mix, geometric_only=True)
    initial = np.zeros(len(amps))
    fn = cost(operators(adjoint(initial), trial.x), weights)
    def objective(x):
        value, slope = adjoint(x, fn)
        error = model @ x + offset
        return value + error @ error, slope + 2*error @ model
    result = minimize(objective, initial, jac=True, method="BFGS", tol=1.e-6, options=dict(maxiter=28))
    if not np.isfinite(result.fun) or result.fun > objective(initial)[0]:
        raise ValueError("No descent in local Normal halo objective")
    delta = mix @ result.x
    return delta * min(1., cap/max(1.e-16, np.max(np.abs(ridge @ delta))))


class PupilStep(NamedTuple):
    weights: tuple[float, ...]
    orders: tuple[float, ...]
    target: float
    angle_weight: float
    ridge: float
    trust: float
    cap: float
    iterations: int


PUPIL_SEARCH = {
    "select1": PupilStep((2.2, 11., 2., 3., 95., 5., 7., 5., .004, 2.), (1., 16., 2., 3.),
                         29.65, .6, .004, .35, 2., 22),
    "mix1": PupilStep((2.1, 18., 2., 3., 98., 6., 7., 5., .005, 3.), (1., 32., 2., 3.),
                      29.62, .5, .003, .45, 3., 33),
    "mix2": PupilStep((2.25, 21., 2., 3., 95., 6., 7., 5., .005, 3.), (1., 21., 2., 3.),
                      29.55, .5, .003, .45, 3., 33),
    "mix3": PupilStep((1.95, 18., 2., 3., 102., 6., 7., 5., .006, 3.), (1., 16., 2., 4.),
                      29.55, .5, .003, .5, 2.5, 32),
    "med1": PupilStep((2.5, 19., 2., 3., 110., 8., 10., 7., .005, 3.), (1., 23., 2., 3.),
                      29.65, .59, .003, .55, 3., 30),
    "med2": PupilStep((2.4, 17., 2., 3., 108., 8., 10., 7., .006, 3.), (1., 18., 2., 3.),
                      29.70, .62, .004, .55, 3., 30),
    "med3": PupilStep((2.5, 18., 2., 3., 100., 8., 10., 7., .006, 3.), (1., 22., 2., 3.),
                      29.52, .55, .004, .55, 3., 30),
}


def load_pupil(profile, folder, start, cache):
    """Match an unrotated full-beam trace to the paired training source and field."""
    report = nf.load_profile(folder/"result.json")
    source, plan = report["source_sampling"], report["illumination"]
    landings = folder/"landings.npz"
    if (report["schema"] != "temsim-normal-transport-v1"
            or source["method"] != "normal-rotated-angular-quadrature-v1"
            or source["azimuths"] != 1 or source["base_count"] != COUNT
            or source["count"] != COUNT or report["emitted"] != COUNT or plan["count"] != COUNT
            or source["seed"] != SEED or plan["seed"] != SEED
            or report["relay_sha256"] != nw._sha(start)
            or source["gun_cache_sha256"] != nw._sha(cache)
            or report["landings_sha256"] != nw._sha(landings)):
        raise ValueError("Pupil does not match the unrotated source, starting relay, gun cache or landings")
    check_dual_gap(plan)
    if (plan["current_A"] != dual_gap_drives(profile, start) or plan["reference"] != nw.reference(profile)
            or not plan["field_sha256"] or plan["field_sha256"] != report["field_sha256"]
            or plan["foil_diameter_um"] != 100. or plan["mode"] != "nano_probe" or plan["round_only"]
            or report["source_sha256"] != profile["source_phase_current_sha256"]):
        raise ValueError("Pupil has the wrong Normal drives, field or aperture")
    nw._positions(report)
    with np.load(landings, allow_pickle=False) as data:
        rays = dict(data)
    nw._check_rays(rays, report)
    if (any(rays[key].shape != (report["sample"], 4) for key in ("entrance", "end"))
            or not all(np.isfinite(rays[key]).all() for key in ("entrance", "end", "energy_eV"))):
        raise ValueError("Invalid pupil phase-space samples")
    return rays, dict(rays=report["sample"], relay_sha256=report["relay_sha256"],
                      gun_cache_sha256=source["gun_cache_sha256"], landings_sha256=report["landings_sha256"])


def pupil_step(fit, amps, state, rays, bins, branch):
    """Keep exact baseline landings and transfer the geometric response only."""
    cfg = PUPIL_SEARCH[branch]
    y, jac, _, _ = state
    size = len(amps)
    flat = (jac[:, :2]*np.sqrt(fit.weights[:, None, None])).reshape(-1, size)
    ridge = np.diag([1.]*8 + [.04] + [1.]*6)
    basis = np.linalg.inv(np.linalg.qr(np.vstack([flat, .004*ridge]), mode="r"))
    transform = basis @ np.linalg.svd(flat @ basis, full_matrices=False)[2].T*.001
    response = jac @ transform
    measured = halo.transfer(fit, rays)(response)
    trace = SimpleNamespace(initial=rays["entrance"], energy=rays["energy_eV"])
    pupil = SimpleNamespace(trace=trace, weights=rays["current_uA"]/rays["current_uA"].sum())
    trial = TrialPupil(pupil, bins, pixels=400, width=WIDTH, measured=False)
    fit.trace(amps, fit.ids[:1])
    adjoint = trial.model(rays["end"], fit.trace.inner[-1, 0, 2], measured[:, :2], geometric_only=True)
    initial = np.zeros(size)
    fn = cost(operators(adjoint(initial), trial.x), cfg.weights)
    geom = np.vstack([np.sqrt(g)*rows for g, rows in zip(cfg.orders, nf.terms(fit, y, response))])
    angle, da = nf._angle(y, jac, fit.weights)
    rows = np.vstack([geom[:, 1:], cfg.ridge*ridge @ transform, .001*cfg.trust*np.eye(size),
                      cfg.angle_weight*(da @ transform)])
    offset = np.r_[geom[:, 0], np.zeros(2*size), cfg.angle_weight*(angle-cfg.target)]

    def objective(x):
        value, slope = adjoint(x, fn)
        error = rows @ x + offset
        return value + error @ error, slope + 2*error @ rows

    result = minimize(objective, initial, jac=True, method="L-BFGS-B", bounds=[(-12., 12.)]*size,
                      options=dict(maxiter=cfg.iterations, gtol=1.e-9, ftol=1.e-12))
    if not np.isfinite(result.fun) or result.fun > objective(initial)[0]:
        raise ValueError("No descent in full-pupil Normal objective")
    x = result.x
    x *= min(1., cfg.cap/max(1.e-16, np.max(np.abs(ridge @ transform @ x))))
    return transform @ x


def export_pair(profile, pair, c2):
    """Change the condenser pair after training without refitting the relay."""
    if c2 is None:
        return dict(C1=pair["C1"], C2=pair["C2"])
    if not np.isfinite(c2):
        raise ValueError("C2 must be a finite current in A")
    match, = dg.pencil_scan(profile, pair["C1"], pair["C2"], [c2])
    return dict(C1=match["C1"], C2=match["C2"])


def score(fit, amps, bins):
    """Reconstruct a wave on the training cohort, avoiding any source extrapolation."""
    fit.anchor(amps)
    tr = fit.trace
    rays = dict(entrance=tr.initial, energy_eV=tr.energy, current_uA=fit.current,
                end=fit.base, axial_field_T=tr.inner[-1, 0, 2])
    stats, image = wave.reconstruct(rays, pixels=768, pitch_nm=.008, energy_bins=bins)
    image /= image.sum()
    axis = (np.arange(len(image))-len(image)//2)*.008
    cx, cy = stats['centroid_xy_nm']
    radius = np.hypot(axis-cx, axis[:, None]-cy)
    geom = nf.terms(fit, fit.base, np.empty((len(fit.base), 2, 0)))
    data = {k: stats[k] for k in ("d50_nm", "d95_nm", "fwhm_nm", "alpha95_mrad", "warnings")}
    data.update(outside_1=float(image[radius>=1.].sum()),
                peak_1_nm2=float(image[radius>=1.].max()/.008**2),
                order5_nm=float(np.linalg.norm(geom[1][:, 0])),
                threefold_nm=float(np.linalg.norm(geom[2][:, 0])),
                sixfold_nm=float(np.linalg.norm(geom[3][:, 0])))
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, required=True, help="B drive JSON prior to this refinement")
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=3072)
    parser.add_argument("--pupil", type=Path, help="Full unrotated Normal transport directory for --start")
    parser.add_argument("--bins", type=int, help="Search bins (16 with --pupil, otherwise 8)")
    parser.add_argument("--steps", nargs="+", choices=(*SEARCH, *PUPIL_SEARCH))
    parser.add_argument("--c2", type=float, help="Export final C2 in A and match C1 after the relay fit")
    args = parser.parse_args()
    if args.bins is None:
        args.bins = 16 if args.pupil else 8
    if args.steps is None:
        args.steps = ["mix2" if args.pupil else "beam1"]
    if args.pupil and (len(args.steps) != 1 or args.steps[0] not in PUPIL_SEARCH):
        parser.error("--pupil requires one step from the starting point: " + ", ".join(PUPIL_SEARCH))
    if not args.pupil and any(name in PUPIL_SEARCH for name in args.steps):
        parser.error("Full-pupil steps require --pupil")
    if not 1 <= args.bins <= 128 or args.pairs <= 0:
        parser.error("Specify positive pairs and 1 to 128 search energy groups")
    with numerical_job(2):
        p = nf.load_profile(nf.default_fem_profile())
        drives = dual_gap_drives(p, args.start)
        pair = read_lenses(drives)
        rays, provenance = (load_pupil(p, args.pupil, args.start, args.gun_cache)
                            if args.pupil else (None, None))
        original = export_pair(p, pair, None)
        final = export_pair(p, pair, args.c2)
        args.output.mkdir(parents=True, exist_ok=False)
        training = SimpleNamespace(c1=pair["C1"], c2=pair["C2"], pairs=args.pairs,
                                   count=COUNT, seed=SEED, gun_cache=args.gun_cache)
        fit = dg.prepare(p, training, initial=drives)
        amps = fit.trace.start.copy()
        history = []
        for j, name in enumerate(["start", *args.steps]):
            step = None
            if j:
                state = fit.derivative(amps, symmetric_step=1.e-5)
                delta = (pupil_step(fit, amps, state, rays, args.bins, name) if rays is not None
                         else propose(fit, amps, state, args.bins, name))
                step = dict(zip(nf.SCALES, delta.tolist(), strict=True))
                amps = nf.restore(fit, amps, state, delta)
            selected = final if j == len(args.steps) else original
            proposal = dg.configuration(p, selected["C1"], selected["C2"], amps)
            stats = score(fit, amps, args.bins)
            history.append(dict(step=j, branch=name, emitted=training.count, seed=training.seed,
                                pairs=args.pairs, bins=args.bins, rays=len(fit.current), pupil=provenance,
                                scaled_step_before_restore=step,
                                training_pair_A=original, exported_pair_A=selected, training_only=stats))
            print(name, stats, flush=True)
            path = args.output/f"drives-{j}.json"
            path.write_text(json.dumps(proposal, indent=2, allow_nan=False), encoding="utf-8")
        (args.output/"history.json").write_text(json.dumps(history, indent=2, allow_nan=False), encoding="utf-8")
        if args.c2 is not None:
            print("Training used", original, "Final export uses", final, "Re-trace this pair before evaluation.")


if __name__ == "__main__":
    main()
