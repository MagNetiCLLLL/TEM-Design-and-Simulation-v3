"""Physical conjugacy for the 480 µm/eV Si selection; straight, finite blades.

Fit from a freshly corrected fixed-mesh 480 reference. Inputs to the fit are
synthetic pencils only. No detector hits, specimen labels or source energies
enter the fit. Use this setting ONLY for the 16.7 ± 1.6 eV selection, not
for the survey. Keep the mechanical slit centre calibration and nominal width
unchanged. External mechanical trim is independent.
"""

from __future__ import annotations

import numpy as np

_ANGLE = 1e-4
_OFFSET = 1e-4  # mm
_D = 0.005  # mm/eV at slit, magnitude
_LOSS = 16.7
_WEIGHTS = np.r_[0.0002, np.ones(10), np.full(10, 0.007), np.full(10, 0.6)]
_UNITS = np.array(
    [0.01, 0.5, 10.0, 500.0, 0.001, 0.05, 200.0, 0.0001, 0.0001, 0.003, 0.0001, 0.003, 0.00016, 1.0]
)


def _pencils(conjugate_mm):
    p = np.zeros((12, 4))
    p[1:3, 2] = [_ANGLE, -_ANGLE]
    p[3, 3] = _ANGLE
    p[6:10] = p[:4]
    # Slopes at the nominal reference. Propagate the pencil in free space
    # from the intended conjugate located upstream of that reference.
    p[:, :2] = p[:, 2:] * conjugate_mm
    p[10:12, 0] = [_OFFSET, -_OFFSET]
    losses = np.r_[np.zeros(4), -0.25, 0.25, np.full(6, _LOSS)]
    return p, losses


def _response(model, drives, p, losses):
    indices = np.r_[model.slit_faces[0], model.planes[0], model.slit_faces[1], model.planes[1]]
    paths = model.pilot(drives, p, losses, indices=indices)
    x = paths[:, 1::2, 0]
    b = (x[1] - x[2]) * (0.5 / _ANGLE)
    dispersion = (x[5] - x[4]) / 0.5
    vertical = paths[3, -1, 1] / _ANGLE
    x2 = 0.5 * (x[1, 0] + x[2, 0]) - x[0, 0]
    y2 = x[3] - x[0]
    shear = (x[7] - x[8]) * 0.5 - b * _ANGLE
    travel = paths[6, 2, 0] - paths[6, 0, 0]
    magnification = (x[10, 0] - x[11, 0]) * (0.5 / _OFFSET)
    return np.r_[x[0], b, dispersion, vertical, x2, y2, shear, travel, magnification]


def _target(x_ev, y_ev, slit_magnification):
    # The two finite blades span 1 mm. Keep 0.50 eV of geometric rejection
    # margin over the blade thickness. A small negative even x term means
    # larger input inclinations see a slightly lower kinetic-loss passband.
    return np.array(
        [
            0.0,
            0.0,
            -0.055,
            5.28,
            -_D,
            0.48,
            0.0,
            -_D * x_ev,
            -_D * y_ev,
            0.48 * y_ev,
            0.0,
            0.0,
            -0.50 * _D,
            slit_magnification,
        ]
    )


def selected(model, drives, *, conjugate_mm=3.35, x_ev=0.028, y_ev=0.025, slit_magnification=-1.455):
    """Re-match the 31 winding currents, leaving the operating mesh untouched.

    The primary angle pencils are launched from a virtual object upstream
    of the nominal entrance. A common 3.35 mm conjugate is the leading-order
    estimate at the Si plasmon, not a change to the projector handoff or to
    any actual electron. x_ev and y_ev specify even energy offsets at
    100 µrad in the respective planes. Positive parameters move the
    passband toward lower kinetic loss for inclined rays.
    """
    p, loss = _pencils(conjugate_mm)
    target = _target(x_ev, y_ev, slit_magnification)
    x = np.asarray(drives, float).copy()
    if x.shape != (31,) or not np.isfinite(x).all():
        raise ValueError("Expected 31 finite winding currents")

    def residual(z):
        return (_response(model, z, p, loss) - target) / _UNITS

    for _ in range(16):
        f = residual(x)
        if np.max(np.abs(f)) < 5.0e-5:
            return x
        jac = []
        for i, weight in enumerate(_WEIGHTS):
            inc = 1.0e-7 if i else 1.0e-9
            trial = x.copy()
            trial[i] += inc
            jac.append((residual(trial) - f) * weight / inc)
        step = np.linalg.lstsq(np.array(jac).T, -f, rcond=1e-7)[0]
        if not np.isfinite(step).all() or np.max(abs(step)) == 0.0:
            break
        x += step * _WEIGHTS * min(1.0, 0.8 / np.max(abs(step)))
    raise ValueError("The Si selected-band winding match did not converge")
