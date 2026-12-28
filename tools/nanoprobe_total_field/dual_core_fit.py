"""Shortlist physical B relay currents with a constrained local wave response.

Use the unrotated 100k baseline as the measured pupil. The search does not
change the energy weights, chromatic correction or apertures. Retrace every
proposal before accepting it. The proxy widths and two-point contrast below
are for search only and cannot establish resolution.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.optimize import minimize
from scipy.signal import resample
from scipy.special import j0, j1

from temsim.cpu_resources import numerical_job
from temsim.fem.illumination import read_lenses
from temsim.fem.normal_default import COUNT, SEED, dual_gap_drives

if __package__:
    from . import dual_halo_fit as halo
    from .normal_halo_fit import transfer
    from .higher_order_fit import UNITS
else:
    import dual_halo_fit as halo
    from normal_halo_fit import transfer
    from higher_order_fit import UNITS

nf = halo.nf

# Disk integrals, half-height ring, doublet overlap at two smoothing
# scales, remote peak. The last four weights act on the geometric RMS
# in pm for all orders, 5-9, threefold and sixfold.
SCALES = np.array([250., 6300., 1200., 3300., 1.e5, 5.e4, 1.e4, 1.e4, .6, 100., 100., 1000.])
CORE = [1.5, .05, .1, .01, .07, .04, .01, .01, .9, .18, .14, .4, .01, .22, .08, .02]
TAIL = [1.65, .07, .1, .02, .27, .05, .02, .01, 1., .095, .09, .9, .02, .24, .14, .02]
PEAK = [1.5, .065, .1, .04, .145, .05, .02, .01, 1., .2, .28, 1.7, .005, .19, .13, .02]
BALANCED = [1.58, .12, .1, .05, .23, .04, .02, .01, 1., .135, .17, .9, .02, .26, .13, .02]
# Proxy upper limits for D95, orders 5-9, threefold, D50 and FWHM
# followed by a scaled coil step cap and minimum angle gain in mrad.
SEARCH = {
    "ca1": (BALANCED, [-3., -.30, -1.75, 0., -.42], 4., .20),
    "ca2": (TAIL, [-2.4, -.35, -2., 0., -.55], 4., .24),
    "ca3": (BALANCED, [-2., -.5, -2.75, .35, -.5], 4., .22),
    "ca4": (TAIL, [-2.4, -.3, -1., -.15, -.35], 4., .28),
    "ca5": (TAIL, [-2.2, -.33, -2., .2, -.45], 5., .34),
    "ag1": (CORE, [-1.8, -.16, -1.2, .7, .5], 3., .13),
    "ag4": (CORE, [-.7, -.08, -.95, 1., .5], 3., .15),
    "be1": (TAIL, [-1.4, -.23, -1.35, .2, -.5], 3.5, .18),
    "be2": (PEAK, [-1.65, -.32, -1.65, 0., -.5], 4., .15),
    "be3": (CORE, [-1.7, -.40, -1.75, 0., -.3], 3.5, .20),
    "be4": (TAIL, [-.95, -.2, -2.5, .15, -.5], 3., .18),
    "be5": (TAIL, [-1.25, -.2, -.65, -.25, -.3], 4., .25),
}


def observables(image, axis):
    """Linearize the two-column valley ratio at the starting peak."""
    width = halo.WIDTH
    n = len(axis)
    cx, cy = image.sum(0) @ axis, image.sum(1) @ axis
    q = np.fft.fftfreq(n, width/n)
    freq = 2*np.pi*np.hypot(q, q[:, None])
    fine = resample(resample(image, 1536, axis=0), 1536, axis=1)
    py, px = (np.asarray(np.unravel_index(fine.argmax(), fine.shape))-768)*.004

    def kernel(x, y, multiplier):
        phase = np.exp(2j*np.pi*(x*q+y*q[:, None]))
        return np.fft.fftshift(np.fft.fft2(phase*multiplier).real)/width**2

    def disk(radius):
        value = freq*radius
        response = np.where(value == 0., 1., 2*j1(value)/np.maximum(1.e-19, value))
        return -kernel(cx, cy, response)*np.pi*radius*radius

    def overlap(sigma):
        blur = np.exp(-.5*(sigma*freq)**2)

        def pair(d):
            return kernel(px-d, py, blur)+kernel(px+d, py, blur)

        valley = pair(.06805)
        columns = kernel(px, py, blur)+.5*pair(.1361)
        peak = np.sum(columns*image)
        return (valley-np.sum(valley*image)/peak*columns)/peak

    cuts = [disk(r) for r in (.0783, .403, .50, .75, 1., 1.25, 1.5, 2.)]
    cuts.extend([kernel(px, py, j0(freq*.0255)-.5), overlap(.018), overlap(.033)])
    matrix = np.stack(cuts).reshape(len(cuts), -1)
    peak_cost = halo.cost(halo.operators(image, axis), np.r_[np.zeros(9), 1.])

    def evaluate(trial):
        return np.r_[matrix @ trial.ravel(), peak_cost(trial)[0]]

    return evaluate


def quadratic(response, size):
    """Single and paired perturbations about a zero-change origin."""
    unit = np.eye(size)
    plus = np.array([response(e) for e in unit])
    minus = np.array([response(-e) for e in unit])
    slope = (plus-minus).T/2
    hessian = np.zeros((len(slope), size, size))
    for i in range(size):
        hessian[:, i, i] = plus[i]+minus[i]
        for k in range(i):
            term = response(unit[i]+unit[k])-plus[i]-plus[k]
            hessian[:, i, k] = hessian[:, k, i] = term
    return slope, hessian


def coordinates(fit, amps, state, rays):
    """Condition the physical current steps and transfer their response to all arrivals."""
    y, jac = state[:2]
    size = len(amps)
    flat = (jac[:, :2]*np.sqrt(fit.weights[:, None, None])).reshape(-1, size)
    ridge = np.diag([1.]*8 + [.04] + [1.]*6)
    basis = np.linalg.inv(np.linalg.qr(np.vstack([flat, .004*ridge]), mode="r"))
    transform = basis @ np.linalg.svd(flat @ basis, full_matrices=False)[2].T*.001
    response = jac @ transform
    measured = transfer(fit, rays)(response)
    terms = nf.terms(fit, y, response)
    angle = nf._angle(y, jac, fit.weights)[1] @ transform
    return measured, terms, transform, ridge @ transform, angle


def trial_pupil(rays, bins):
    trace = SimpleNamespace(initial=rays["entrance"], energy=rays["energy_eV"])
    weights = rays["current_uA"]/rays["current_uA"].sum()
    measured = SimpleNamespace(trace=trace, weights=weights)
    return halo.TrialPupil(measured, bins, pixels=400, width=halo.WIDTH, measured=True)


def angular_slope(pupil, end, bz, deriv, measure, start, fixed):
    """Restore angular response along the six weakest position directions."""
    size = deriv.shape[-1]
    adjustment = np.zeros((len(SCALES), size))

    def remap(x):
        model = pupil.model(end+deriv @ x, bz, np.empty((len(end), 2, 0)), geometric_only=True)
        return (measure(model(np.empty(0)))-start)*SCALES

    # Dampen the remote terms, which sample only a few bright pixels.
    for k, step in enumerate([.9, 2., 2., 2., 2., 2.], start=size-6):
        e = np.eye(size)[k]*step
        correction = ((remap(e)-fixed(e))-(remap(-e)-fixed(-e)))/(2*step)
        correction[[4, 5, 6, 7, 11]] *= .6
        adjustment[:, k] = correction
    return adjustment


def build_response(fit, amps, state, rays):
    """Fit pupil changes in locally normalized physical current coordinates."""
    measured, terms, transform, penalty, angle = coordinates(fit, amps, state, rays)
    deriv = measured/UNITS[None, :, None]
    pupil = trial_pupil(rays, 16)
    fit.trace(amps, fit.ids[:1])
    bz = fit.trace.inner[-1, 0, 2]
    trial = pupil.model(rays["end"], bz, deriv[:, :2]*1.e9, geometric_only=True)
    baseline = trial(np.zeros(len(amps)))
    measure = observables(baseline, pupil.x)
    start = measure(baseline)

    def fixed(x):
        return (measure(trial(x))-start)*SCALES

    slope, hessian = quadratic(fixed, len(amps))
    slope += angular_slope(pupil, rays["end"], bz, deriv, measure, start, fixed)

    def changes(x):
        wave = slope @ x+.5*(x @ hessian @ x)
        geometry = [(np.linalg.norm(v[:, 0]+v[:, 1:] @ x)-np.linalg.norm(v[:, 0]))*1.e3
                    for v in terms]
        return np.r_[wave, geometry]

    return changes, transform, penalty, angle


def propose(model, branch):
    changes, transform, penalty, angle = model
    weights, limits, cap, gain = SEARCH[branch]

    def objective(x):
        return weights @ changes(x)+.0015*(x @ x)+.02*np.sum((penalty @ x)**2)

    def margins(x):
        v = changes(x)
        return np.r_[cap-penalty @ x, cap+penalty @ x, angle @ x-gain, .9-angle @ x,
                     np.asarray(limits)-v[[1, 13, 14, 0, 8]]]

    size = len(angle)
    result = minimize(objective, np.zeros(size), method="SLSQP", bounds=[(-22., 22.)]*size,
                      constraints={"type": "ineq", "fun": margins}, options=dict(maxiter=220, ftol=1.e-8))
    if not result.success or not np.isfinite(result.fun) or np.min(margins(result.x)) < -1.e-6:
        raise ValueError(f"Infeasible local proposal {branch} ({result.message})")
    return transform @ result.x


def run(description, branches, build, search):
    """Trace the common training set and export independent relay proposals."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("output", type=Path)
    parser.add_argument("--start", type=Path, required=True)
    parser.add_argument("--pupil", type=Path, required=True)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--branches", nargs="+", choices=branches, required=True)
    parser.add_argument("--c2", type=float, default=-1.013)
    args = parser.parse_args()
    with numerical_job(2):
        profile = nf.load_profile(nf.default_fem_profile())
        drives = dual_gap_drives(profile, args.start)
        pair = read_lenses(drives)
        rays, provenance = halo.load_pupil(profile, args.pupil, args.start, args.gun_cache)
        final = halo.export_pair(profile, pair, args.c2)
        args.output.mkdir(parents=True, exist_ok=False)
        training = SimpleNamespace(c1=pair["C1"], c2=pair["C2"], pairs=3072,
                                   count=COUNT, seed=SEED, gun_cache=args.gun_cache)
        fit = halo.dg.prepare(profile, training, initial=drives)
        amps = fit.trace.start.copy()
        fit.anchor(amps)
        state = fit.derivative(amps, symmetric_step=1.e-5)
        model = build(fit, amps, state, rays)
        steps = {}
        for branch in args.branches:
            delta = search(model, branch)
            currents = nf.restore(fit, amps, state, delta)
            proposal = halo.dg.configuration(profile, final["C1"], final["C2"], currents)
            steps[branch] = dict(zip(nf.SCALES, delta.tolist(), strict=True))
            (args.output/f"{branch}.json").write_bytes((json.dumps(proposal, indent=2, allow_nan=False)+"\n").encode())
        halo.nw._save(args.output/"history.json", dict(pupil=provenance, scaled_steps=steps))


def main():
    run(__doc__, SEARCH, build_response, propose)


if __name__ == "__main__":
    main()
