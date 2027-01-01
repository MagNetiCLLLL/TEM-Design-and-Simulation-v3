"""Explore alternate signed series-current directions on the four-image branch.

The search is independent of the production column transport. Use a midpoint
slice model only to locate promising directions. Refit each candidate on the
same 0.05 mm RK4 optical transfer as the calibrated operating points and
reject unresolved conjugates or other image counts. This is a multistart
search, not a global optimality certificate.
"""
import argparse
import json
from pathlib import Path

import numpy as np
from numba import njit
from scipy.interpolate import CubicSpline
from scipy.optimize import minimize, root_scalar
from scipy.stats import qmc

from tools.nanoprobe_total_field.calibrate_coil_projection import (
    PROJECTORS, SAMPLE_MM, STEP_MM, audit, column, meridional,
)


@njit(cache=True)
def _trial(fixed, drive, h, scale):
    """Continuous phase for shooting the fifth real zero to the camera."""
    b, d, zeros = 0., 1., 0
    peak = 0.
    for j in range(len(fixed)):
        k = abs(fixed[j] + scale*drive[j])
        if h*k >= np.pi:
            return np.inf, 0., np.inf
        c = np.cos(h*k)
        s = np.sin(h*k)
        old = b
        b, d = c*b+(s/k if k else h)*d, c*d-k*s*b
        if old*b < 0. or (old != 0. and b == 0.):
            zeros += 1
        peak = max(peak, abs(b))
    phase = zeros*np.pi + np.arctan2(abs(b), (-1 if zeros%2 else 1)*100.*d)
    return phase-5*np.pi, d, peak


def shoot(rows, h, direction):
    """Scale a direction until the specimen and camera become conjugate."""
    unit = direction/np.linalg.norm(direction)
    variable = unit @ rows[1:]
    fixed = rows[0]

    def angle(t):
        return _trial(fixed, variable, h, t)[0]

    if angle(0.) >= 0 or angle(180.) <= 0:
        return None
    scale = root_scalar(angle, bracket=(0., 180.), xtol=1.e-10).root
    residual, d, peak = _trial(fixed, variable, h, scale)
    if abs(residual) > 1.e-5 or d >= 0:
        return None
    return -1./d, unit*scale, peak


def search(basis, currents, power=10):
    fixed = currents[:-4] @ basis[:-4]
    rows = np.vstack((fixed, basis[-4:]))
    # Sample the optical coefficients at centers of equal-width slices.
    n = (len(fixed)-1)//2
    slices = 720
    stride = n/slices
    coarse = np.ascontiguousarray(CubicSpline(
        np.linspace(0., n, len(fixed)), rows, axis=1
    )((np.arange(slices)+.5)*stride))

    def match(v):
        return shoot(coarse, stride*STEP_MM, v)

    directions = 2.*qmc.Sobol(4, scramble=True, seed=471).random_base2(power)-1.
    distinct = {}
    for direction in directions:
        candidate = match(direction)
        if candidate is None:
            continue
        key = tuple(np.sign(direction))
        if key not in distinct or candidate[0] > distinct[key][0]:
            distinct[key] = candidate
    answers = []
    for gain, direction, _ in distinct.values():
        anchor = np.argmax(abs(direction))
        mask = np.arange(4) != anchor
        seed = direction / abs(direction[anchor])

        def vector(x):
            v = seed.copy()
            v[mask] = x
            return v

        def score(x):
            candidate = match(vector(x))
            return -np.log(candidate[0]) if candidate else 100.

        fit = minimize(score, seed[mask], method="Nelder-Mead",
                       options=dict(maxiter=190, xatol=1.e-6))
        candidate = match(vector(fit.x))
        if not candidate:
            continue
        free = candidate[1] @ basis[-4:]

        def residual(t):
            return meridional(fixed+t*free, STEP_MM, SAMPLE_MM)[1]

        refine = root_scalar(residual, x0=1., x1=1.00001, xtol=1.e-13)
        if not refine.converged:
            continue
        exact = audit(fixed+refine.root*free)
        if len(exact["intermediate_images_mm"]) != 4 or abs(exact["image_residual_b_mm"]) > 1.e-6:
            continue
        answers.append(dict(
            seed_signs=np.sign(direction).astype(int).tolist(), seed_gain=gain,
            currents_a=dict(zip(PROJECTORS, (candidate[1]*refine.root).tolist(), strict=True)),
            gain=exact["lab_position_gain_norm"], peak_abs_b_mm=exact["peak_abs_b_mm"],
            intermediate_images_mm=exact["intermediate_images_mm"],
            camera_b_mm=exact["image_residual_b_mm"]))
    if not answers:
        raise ValueError("No verified four-image candidate")
    return dict(directions=len(directions), midpoint_step_mm=stride*STEP_MM,
                verification_step_mm=STEP_MM,
                candidates=sorted(answers, key=lambda r: -r["gain"]))


def main():
    from temsim import input_io
    from temsim.editor_batch_gun import restore_job

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("request", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    request = json.loads(args.request.read_bytes())
    if request["context"]["method"] != "coil":
        parser.error("Use an Ideal Coil batch request")
    state = restore_job(request)
    with input_io.input_scope(state, inherit=False):
        basis, currents, _ = column(state)
        result = search(basis, currents)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
