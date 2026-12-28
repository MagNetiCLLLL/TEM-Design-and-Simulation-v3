"""Linearized pupil-edge penalty for the distant Large Angle halo."""
from __future__ import annotations

import numpy as np

from temsim.fem.large_angle_wave import _jacobian


def edge_rows(qmap, weight):
    """Return square-root residuals and their drive derivatives on the unit circle.

    The polynomial axes are the two incident coordinates, the two canonical
    direction cosines, and [value, drive derivatives...]. A tangent t on the
    incident rim maps to J t. For uniform illumination, intensity scales as
    1/det J and the mapped edge length scales as |J t|. Their product b is a
    proxy for the sharp pupil's contribution to the integrated remote halo.

    The merit is weight * mean(b) / B0. B0 is the mean at this linearization,
    held fixed when taking derivatives. Re-evaluate the actual wave on every
    candidate to include its nonuniform illumination, phase and energy spread.
    """
    qmap = np.asarray(qmap)
    if (qmap.ndim != 4 or qmap.shape[2] != 2 or min(qmap.shape[:2]) < 2
            or qmap.shape[-1] < 1 or not np.isrealobj(qmap) or not np.isfinite(qmap).all()
            or not np.isfinite(weight) or weight < 0.):
        raise ValueError("Require a real pupil map with finite derivatives and a nonnegative edge weight")
    theta = np.arange(256)*(2.*np.pi/256.)
    rim = np.column_stack((np.cos(theta), np.sin(theta)))
    tangent = np.column_stack((-rim[:, 1], rim[:, 0]))
    # _jacobian expects a single output axis. Restore [point, component, drive, input].
    gradient = _jacobian(qmap.reshape(*qmap.shape[:2], -1), rim).reshape(len(rim), 2, qmap.shape[-1], 2)
    jac, djac = gradient[:, :, 0], gradient[:, :, 1:]
    det = np.linalg.det(jac)
    if not np.isfinite(det).all() or np.min(det) <= 1.e-6*np.max(det):
        raise ValueError("The pupil has a folded or singular boundary")

    jt = np.einsum("nij,nj->ni", jac, tangent)
    length2 = np.einsum("ni,ni->n", jt, jt)
    b = np.sqrt(length2)/det
    residual = np.sqrt(weight*b/(len(rim)*b.mean()))
    # d log b = (J t) . (dJ t) / |J t|² - tr(inv(J) dJ).
    sensitivity = jt[:, :, None]*tangent[:, None, :]/length2[:, None, None]
    sensitivity -= np.linalg.inv(jac).swapaxes(1, 2)
    dlog = np.einsum("nij,nikj->nk", sensitivity, djac)
    return np.column_stack((residual, .5*residual[:, None]*dlog))
