"""Optional EELS response correction. Counted impacts and native readout stay separate."""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


def uniform(axis, values, step=0.01):
    """Redistribute integrated pixel signals by physical energy-bin overlap."""
    axis = np.asarray(axis, float)
    values = np.asarray(values, float)
    if (
        axis.ndim != 1
        or len(axis) < 3
        or values.shape != axis.shape
        or not np.isfinite(axis).all()
        or not np.isfinite(values).all()
        or not np.all(np.diff(axis) > 0)
        or not np.isfinite(step)
        or step <= 0
    ):
        raise ValueError("Expected finite readouts on increasing calibrated channels")
    edges = np.r_[
        1.5 * axis[0] - 0.5 * axis[1], 0.5 * (axis[1:] + axis[:-1]), 1.5 * axis[-1] - 0.5 * axis[-2]
    ]
    target = step * np.arange(np.floor(edges[0] / step), np.ceil(edges[-1] / step) + 1)
    integrals = np.interp(target, edges, np.r_[0.0, np.cumsum(values)])
    return 0.5 * (target[1:] + target[:-1]), np.diff(integrals)


def restore(axis, readout, reference, *, iterations=16, step=0.01, half_width=1.0):
    """Regularized Richardson-Lucy estimate using a disjoint measured zero-loss line.

    No line count, spacing, true loss or particle weights enter the inversion.
    Use a local shift-invariant kernel after energy calibration. Truncate negative
    electronic fluctuations only on the working copies for the positive model.
    """
    if not isinstance(iterations, int) or not 1 <= iterations <= 100:
        raise ValueError("Invalid response iteration count")
    energies, ref = uniform(axis, reference, step)
    _, data = uniform(axis, readout, step)
    n = int(round(half_width / step))
    peak = int(np.argmax(ref))
    if n < 1 or peak < n or peak + n >= len(ref) or ref[peak] <= 0 or data.max() <= 0:
        raise ValueError("Insufficient measured support for EELS response")
    kernel = np.maximum(0, ref[peak - n : peak + n + 1])
    kernel /= kernel.sum()
    positive = np.maximum(data, 0)
    # The transpose uses the reversed asymmetric kernel. No periodic wrapping
    # or extra observations beyond the finite detector.
    transpose = kernel[::-1]
    coverage = np.convolve(np.ones_like(positive), transpose, "same")
    estimate = np.full_like(positive, positive.mean())
    for _ in range(iterations):
        predicted = np.convolve(estimate, kernel, "same")
        update = np.convolve(positive / np.maximum(predicted, 1.0e-12), transpose, "same")
        # One-bin Gaussian regularization limits amplification of discrete
        # reference fluctuations. Reflection preserves the integrated update.
        estimate = gaussian_filter1d(estimate * update / coverage, 1.0, mode="reflect")
    return energies, data, ref, estimate
