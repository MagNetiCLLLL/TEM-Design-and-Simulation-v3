"""Reproducible FEM pencil matcher for the 12 mm/eV EELS branch.

Pass Match(data, E, step=0.5) and eels_native.installed(meta, E). The model
must use the current fixed mesh. No spectra or history files are consulted.

Detector convention for entrance x in units of 50 nm, u and v in units of
100 urad, and L = reference minus kinetic energy in eV:

    x_detector_mm / D = offset + L + X*x + B*u + Cuu*u**2 + Cvv*v**2
                        + Cuuu*u**3 + Cuvv*u*v**2 + CuE*u*L + ...

x points outwards. Positive coefficients move the spot toward higher loss.
D is in mm/eV, X, B and the geometric coefficients are eV per normalized
monomial, CuE is eV per normalized u per eV of loss. Magnification in x is
X*D/0.00005. B is the linear part, the finite +/-100 urad angular response
contains B+Cuuu. CuE is a finite difference between 0 and +0.25 eV, and
the other coefficients are symmetric finite differences at L=0.

The slit centre and vertical detector focus are retained. Slit focus and
dispersion are free. This is for the survey guard, not precision selection.
Validate each candidate through the finite blades, outer grid, active area
and native channel calibration before evaluating a spectrum.
"""

from __future__ import annotations

import numpy as np

_WEIGHTS = np.r_[0.0002, np.ones(10), np.full(10, 0.007), np.full(10, 0.6)]
# A free mixed cubic is the preferred trajectory. When explicitly controlling
# it, give M03, M06 and M07 more sextupole authority to avoid forcing large
# changes of the quadrupole transfer near the Cuvv turning point.
_MIXED_WEIGHTS = np.r_[_WEIGHTS[:21], 4.0, 4.0, 12.0, 1.0, 1.0, 10.0, 12.0, 1.0, 1.0, 1.0]
_UNITS = np.array(
    [
        0.01,
        0.5 / 12,
        0.001,
        0.005,
        0.001,
        0.05,
        0.02,
        0.001,
        0.003 / 12,
        0.003 / 12,
        0.0002,
        0.0002,
        0.0002,
    ]
)
_CORE = [0, 1, 3, 5, 6, 7, 8, 9, 10]
_CHROM = _CORE + [12]
_ALL = _CORE + [11, 12]


def _pencils():
    h = np.diag([5.0e-5, 5.0e-5, 1.0e-4, 1.0e-4])
    states = np.vstack(
        (
            np.zeros(4),
            h,
            -h,
            np.zeros((2, 4)),
            0.5 * h[2],
            -0.5 * h[2],
            0.5 * h[2] + h[3],
            -0.5 * h[2] + h[3],
            h[2],
            -h[2],
        )
    )
    losses = np.zeros(len(states))
    losses[9:11] = [-0.25, 0.25]
    losses[-2:] = 0.25
    return states, losses


_INPUT = _pencils()


def _sample(model, drives):
    # Use a fixed 12 mm reference for numerical conditioning even during
    # gain continuation. Convert to actual mm/eV in the public response.
    p = model.pilot(drives, *_INPUT)
    a = p[:, :, 0]
    tilt = (a[3] - a[7]) * 0.5
    position = (a[1] - a[5]) * 0.5
    vertical = p[4, -1, 1]
    d = (a[10] - a[9]) / 0.5
    uu = (a[3] + a[7]) * 0.5 - a[0]
    vv = (a[4] + a[8]) * 0.5 - a[0]
    c30 = (tilt - (a[11] - a[12])) / 0.75
    c12 = a[13] - a[14] - a[11] + a[12]
    du = (a[15] - a[16]) * 0.5 - tilt
    return np.r_[
        a[0, 0],
        a[0, 1] / 12,
        tilt[0],
        tilt[1] / 12,
        d[0],
        d[1],
        vertical,
        position[1] / 12,
        uu[1] / 12,
        vv[1] / 12,
        c30[1] / 12,
        c12[1] / 12,
        du[1] / 12,
    ]


def response(model, drives):
    """Return the fitted-plane coefficients and the unconstrained slit response."""
    y = _sample(model, drives)
    if not np.isfinite(y).all() or y[5] <= 0:
        raise ValueError("Degenerate EELS pencil transfer")
    k = 12.0 / y[5]
    return {
        "D": y[5],
        "B": (y[3] - y[10]) * k,
        "Cuu": y[8] * k,
        "Cvv": y[9] * k,
        "X": y[7] * k,
        "Cuuu": y[10] * k,
        "Cuvv": y[11] * k,
        "CuE": y[12] * k / 0.25,
        "detector_x_mm": 12.0 * y[1],
        "detector_y_per_v_mm": y[6],
        "slit_x_mm": y[0],
        "slit_x_per_u_mm": y[2],
        "slit_mm_per_ev": y[4],
        "position_magnification": 12.0 * y[7] / 5.0e-5,
    }


def _step(model, x, target, rows, trust, iterations, *, centered=False):
    weights = _MIXED_WEIGHTS if 11 in rows else _WEIGHTS
    for _ in range(iterations):
        base = _sample(model, x)
        error = ((base - target) / _UNITS)[rows]
        if not np.isfinite(error).all():
            raise ValueError("Nonfinite EELS focus response")
        if np.max(abs(error)) < 0.0005:
            break
        columns = []
        for i, weight in enumerate(weights):
            dx = 1.0e-7 if i else 1.0e-9
            if centered:
                # The mixed cubic is a small difference of four offsets.
                # Larger symmetric probes keep its Jacobian above integration
                # roundoff without introducing a first-order step bias.
                dx = 1.0e-8 if i == 0 else (1.0e-7 if 11 <= i < 21 else 1.0e-5)
            trial = x.copy()
            trial[i] += dx
            if centered:
                neg = x.copy()
                neg[i] -= dx
                columns.append((_sample(model, trial) - _sample(model, neg)) * (0.5 / dx) * weight)
            else:
                columns.append((_sample(model, trial) - base) / dx * weight)
        jac = np.array(columns).T[rows] / _UNITS[rows, None]
        step = np.linalg.lstsq(jac, -error, rcond=1.0e-8)[0]
        size = np.max(abs(step))
        if not (np.isfinite(size) and size > 0):
            raise ValueError("Nonfinite or null EELS current change")
        x = x + weights * step * min(1.0, trust / size)
    return x, np.max(abs(error))


def _origin(model, drives):
    # First recapture the cubic branch, then the mixed angle-energy focus.
    # The three fixed schedules retain the same trajectory through current
    # space even though there are many physically distinct solutions.
    x = drives.copy()
    for count, steps, trust, rows, values in (
        (30, 10, 0.04, _CORE, [-0.001, 0.004, 0.0, 0.0, 0.0]),
        (24, 20, 0.05, _CHROM, [-0.0004, 0.003, 0.0, 0.0, -0.0001]),
    ):
        start = _sample(model, x)
        target = start.copy()
        target[[0, 1, 6, 8, 9]] = 0.0
        target[5] = 12.0
        target[[3, 7, 10, 11, 12]] = values
        for i in range(1, count + 1):
            aim = start + (target - start) * (i / count)
            x, error = _step(model, x, aim, rows, trust, steps)
            if error > 0.01:
                raise ValueError(f"Unable to reach neutral branch at {i}/{count}: {error:g}")
    target = _sample(model, x)
    target[[0, 1, 3, 6, 8, 9, 10, 12]] = 0.0
    target[5] = 12.0
    x, error = _step(model, x, target, _CHROM, 0.05, 15)
    if error > 0.001:
        raise ValueError(f"Unable to centre neutral branch: {error:g}")
    return x


def _walk(model, x, start, target, rows, depth=0):
    trial, error = _step(model, x, target, rows, 0.035 if 11 in rows else 0.05, 20, centered=True)
    if error < 0.001:
        return trial
    if depth == 3:
        raise ValueError(f"Requested EELS solution did not converge: {error:g}")
    middle = 0.5 * (start + target)
    midway = _walk(model, x, start, middle, rows, depth + 1)
    return _walk(model, midway, middle, target, rows, depth + 1)


def match(
    model, initial, *, D=12.0, B=0.0, Cuu=0.0, Cvv=0.0, X=None, Cuuu=0.0, Cuvv=None, CuE=0.0, neutral=None
):
    """Return 31 signed drives. Supply neutral=match(model, initial) for fast repeated trials.

    X=None retains the seed's energy-equivalent position response. Cuvv=None
    leaves the mixed cubic free, which is much less stiff than prescribing it.
    A failed continuation raises ValueError and never returns a partial fit.
    """
    x = np.asarray(initial if neutral is None else neutral, dtype=float).copy()
    if x.shape != (31,) or not np.all(np.isfinite(x)):
        raise ValueError("Expected 31 finite currents")
    if neutral is None:
        x = _origin(model, x)
    start = _sample(model, x)
    if X is None:
        X = start[7] * 12 / start[5]
    target = start.copy()
    target[[0, 1, 6]] = 0
    target[5] = D
    target[[3, 7, 8, 9, 10, 12]] = np.array([B + Cuuu, X, Cuu, Cvv, Cuuu, 0.25 * CuE]) * (D / 12)
    if Cuvv is not None:
        target[11] = Cuvv * D / 12
    if not np.isfinite(target).all() or not 12 <= D <= 15.8:
        raise ValueError("Use finite targets and D between 12 and 15.8 mm/eV")
    rows = _CHROM if Cuvv is None else _ALL
    if np.max(abs(((start - target) / _UNITS)[rows])) >= 0.0005:
        x = _walk(model, x, start, target, rows)
    actual = _sample(model, x)
    if not np.isfinite(actual).all() or np.max(abs(((actual - target) / _UNITS)[rows])) > 0.001:
        raise ValueError("Requested EELS response out of tolerance")
    return x
