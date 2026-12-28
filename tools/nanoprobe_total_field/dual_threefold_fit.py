"""Shortlist Normal B relay currents with threefold and high-order constraints.

Use the unrotated 100k baseline for --start, --pupil and --gun-cache.
A 16-band local quadratic fit is corrected by a 128-band phase adjoint
and by perturbations of the angular map. Each energy group retains its
incident weight. The independent condenser pair changes only on export.
Search targets rank candidates. Replay the exported currents with
normal_transport.py and dual_normal_wave.py before measuring the probe.

The branch names c1 and c2 select alternate relay penalties. Only --c2
sets a condenser current, with C1 matched to the starting conjugate.
Finite differences and nonlinear restoration can amplify roundoff. Use
the exact exported JSON, not a new search, for cross-machine comparisons.
"""
from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.optimize import minimize

if __package__:
    from . import dual_core_fit as core
else:
    import dual_core_fit as core


class Bounds(NamedTuple):
    """Upper bounds on changes in the search proxies, followed by fit controls."""
    d95: float
    high_pm: float
    threefold_pm: float
    gain_mrad: float
    outside: float
    d50: float
    width: float
    cap: float
    trust: float
    threefold_weight: float


SEARCH = {
    "w7": Bounds(-2.3, -.08, -3., .18, -2.5, -1., -.6, 5.5, .0015, .20),
    "c1": Bounds(-3.8, -.02, -2., .206, -4., -.78, -.6, 5., .0016, .18),
    "c2": Bounds(-3.5, -.02, -3., .22, -4.6, -.72, -.52, 5.5, .0015, .23),
    "c5": Bounds(-3.25, -.08, -2., .25, -5., -.72, -.65, 5., .0016, .16),
}
# The core fit's eight enclosed-current cuts, half-height ring and distant
# maximum are retained. Doublet contrast is measured separately downstream.
COLUMNS = [*range(9), 11]
SCALES = core.SCALES[COLUMNS]
BANDS = [0, 1, 4, 8]


def observable(operators):
    matrix = operators[0].reshape(9, -1)
    peak = core.halo.cost(operators, np.r_[np.zeros(9), 1.])

    def evaluate(image):
        return np.r_[matrix @ image.ravel(), peak(image)[0]]
    return evaluate


def energy_slope(trial, fine, zero, coarse_cuts, fine_cuts):
    """Estimate the change in the four most sensitive slopes at 128 groups."""
    result = np.zeros((len(SCALES), len(zero)))
    # Use the same reference operators at both energy resolutions.
    coarse = coarse_cuts.reshape(9, -1)
    for i, e in enumerate(np.eye(len(zero))):
        plus = coarse @ trial(e).ravel()
        minus = coarse @ trial(-e).ravel()
        result[BANDS, i] = .5*(minus-plus)[BANDS]
    for k in BANDS:
        cut = fine_cuts[k]
        result[k] += fine(zero, lambda w: (np.sum(cut*w), cut))[1]
    return result


def build_response(fit, amps, state, rays):
    """Construct a fixed-aperture local model in scaled relay coordinates."""
    measured, terms, transform, penalty, angle = core.coordinates(fit, amps, state, rays)
    pupil = core.trial_pupil(rays, 16)
    fit.trace(amps, fit.ids[:1])
    bz = fit.trace.inner[-1, 0, 2]
    end = rays["end"]
    trial = pupil.model(end, bz, measured[:, :2], geometric_only=True)
    zero = np.zeros(len(amps))
    baseline = trial(zero)
    measure = core.observables(baseline, pupil.x)
    start = measure(baseline)

    def fixed(x):
        return (measure(trial(x))-start)*core.SCALES

    deriv = measured/core.UNITS[None, :, None]
    angular = core.angular_slope(pupil, end, bz, deriv, measure, start, fixed)
    # This search used the angular sensitivities rounded to three decimal
    # places in scaled units. Recompute them on the supplied trace.
    angular = angular[COLUMNS].round(3)
    operators = core.halo.operators(baseline, pupil.x, half_current=.078313,
                                    containment=.40422, half_height=.0259)
    local = observable(operators)
    initial = local(baseline)
    slope, hessian = core.quadratic(lambda x: local(trial(x))-initial, len(amps))

    fine = core.trial_pupil(rays, 128)
    adjoint = fine.model(end, bz, measured[:, :2], geometric_only=True)
    correction = energy_slope(trial, adjoint, zero, core.halo.operators(baseline, pupil.x)[0],
                              core.halo.operators(adjoint(zero), fine.x)[0])
    linear = (slope+.35*correction)*SCALES[:, None]+angular
    curvature = hessian*SCALES[:, None, None]

    def geometry(x):
        return np.array([np.linalg.norm(t[:, 0]+t[:, 1:] @ x)*1.e3 for t in terms])

    base = geometry(zero)

    def changes(x):
        return np.r_[linear @ x+.5*(x @ curvature @ x), geometry(x)-base]
    return changes, transform, penalty, angle


def propose(model, branch):
    """Solve the bounded local fit and reject infeasible or nonfinite steps."""
    changes, transform, penalty, angle = model
    cfg = SEARCH[branch]
    weights = np.array([1., .025, .12, .1, .06, .04, .02, .02, .7, .12,
                        .008, .13, cfg.threefold_weight, .01])
    targets = np.array([cfg.d95, cfg.high_pm, cfg.threefold_pm, cfg.outside, cfg.d50, cfg.width])

    def objective(x):
        return weights @ changes(x)+cfg.trust*x @ x+.006*np.sum((penalty @ x)**2)

    def margins(x):
        return np.r_[cfg.cap-np.abs(penalty @ x), angle @ x-cfg.gain_mrad, .29-angle @ x,
                     targets-changes(x)[[1, 11, 12, 4, 0, 8]]]

    result = minimize(objective, np.zeros(len(angle)), method="SLSQP", bounds=[(-22., 22.)]*len(angle),
                      constraints={"type": "ineq", "fun": margins}, options=dict(maxiter=130, ftol=2.e-8))
    if (not result.success or not np.isfinite(result.fun) or not np.isfinite(result.x).all()
            or not np.all(margins(result.x) >= -1.e-6)):
        raise ValueError(f"Infeasible threefold proposal {branch} ({result.message})")
    return transform @ result.x


def main():
    core.run(__doc__, SEARCH, build_response, propose)


if __name__ == "__main__":
    main()
