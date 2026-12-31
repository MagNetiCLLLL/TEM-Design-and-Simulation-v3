"""Fixed-knot not-a-knot splines for repeatedly edited FEM field tables."""

from __future__ import annotations

from numba import njit
import numpy as np
from scipy.linalg import solve_banded


@njit(nogil=True, cache=True)
def _solve(a, b):
    """DGTSV elimination and pivot order with independent RHS columns contiguous."""
    upper, diag, lower = a
    n, width = b.shape
    for i in range(n-1):
        if abs(diag[i]) >= abs(lower[i]):
            factor = lower[i]/diag[i]
            diag[i+1] -= factor*upper[i+1]
            for j in range(width):
                b[i+1, j] -= factor*b[i, j]
            lower[i] = 0.
        else:
            factor = diag[i]/lower[i]
            diag[i] = lower[i]
            following = diag[i+1]
            diag[i+1] = upper[i+1]-factor*following
            upper[i+1] = following
            if i < n-2:
                lower[i] = upper[i+2]
                upper[i+2] = -factor*lower[i]
            for j in range(width):
                value = b[i, j]
                b[i, j] = b[i+1, j]
                b[i+1, j] = value-factor*b[i+1, j]
    for j in range(width):
        b[n-1, j] /= diag[-1]
        b[n-2, j] = (b[n-2, j]-upper[-1]*b[n-1, j])/diag[-2]
    for i in range(n-3, -1, -1):
        for j in range(width):
            b[i, j] = (b[i, j]-upper[i+1]*b[i+1, j]-lower[i]*b[i+2, j])/diag[i]
    return b


@njit(nogil=True, cache=True)
def _rhs(h, values, b):
    for i in range(1, len(values)-1):
        for k in range(values.shape[1]):
            left = (values[i, k]-values[i-1, k])/h[i-1]
            right = (values[i+1, k]-values[i, k])/h[i]
            b[i, k] = 3*(h[i]*left+h[i-1]*right)


@njit(nogil=True, cache=True)
def _coeff(z, values, derivatives, out):
    for i in range(len(z)-1):
        h = z[i+1]-z[i]
        for k in range(values.shape[1]):
            secant = (values[i+1, k]-values[i, k])/h
            t = (derivatives[i, k]+derivatives[i+1, k]-2*secant)/h
            out[0, i, k] = t/h
            out[1, i, k] = (secant-derivatives[i, k])/h-t
            out[2, i, k] = derivatives[i, k]
            out[3, i, k] = values[i, k]


def coefficients(z, values, derivatives):
    """Return the full descending cubic coefficient table, shape (4, n-1, width)."""
    if values.ndim != 2 or values.shape != derivatives.shape or len(z) != len(values):
        raise ValueError("Invalid live Hermite arrays")
    out = np.empty((4, len(z)-1, values.shape[1]))
    _coeff(z, values, derivatives, out)
    return out


class LiveSpline:
    """One fixed axis. Solve the complete system even for a local edit.

    Check the first solve against SciPy on this host, including both endpoint
    equations. If the LAPACK build rounds differently use its own solver.
    """

    def __init__(self, z):
        self.z = np.asarray(z, dtype=np.float64)
        self.h = h = np.diff(self.z)
        if (self.z.ndim != 1 or len(z) < 4 or not np.isfinite(self.z).all() or np.any(h <= 0.)):
            raise ValueError("Live cubic splines need at least four increasing knots")
        self.a = a = np.zeros((3, len(z)))
        a[1, 1:-1] = 2*(h[:-1]+h[1:])
        a[0, 2:] = h[:-1]
        a[2, :-2] = h[1:]
        a[1, 0], a[1, -1] = h[1], h[-2]
        a[0, 1] = self.z[2]-self.z[0]
        a[2, -2] = self.z[-1]-self.z[-3]
        self.rhs = self.native = None

    def slopes(self, values, changed_end=None):
        """Values after changed_end must be unchanged from the previous call."""
        if values.ndim != 2 or len(values) != len(self.z) or values.dtype != np.float64:
            raise ValueError("Expected float64 columns over all axial knots")
        if self.rhs is None or self.rhs.shape != values.shape:
            self.rhs = np.empty(values.shape)
            self.native = None
            changed_end = None
        n = len(values)
        rows = n if changed_end is None else min(n, changed_end+2)
        h, b = self.h, self.rhs
        left, right = self.a[0, 1], self.a[2, -2]
        _rhs(h, values[:rows], b)
        diff = np.diff(values[:3], axis=0)/h[:2, None]
        b[0] = ((h[0]+2*left)*h[1]*diff[0]+h[0]**2*diff[1])/left
        if rows == n:
            diff = np.diff(values[-3:], axis=0)/h[-2:, None]
            b[-1] = (h[-1]**2*diff[0]+(2*right+h[-1])*h[-2]*diff[1])/right
        if self.native is not False:
            result = _solve(self.a.copy(), b.copy())
            if self.native is True:
                return result
        reference = solve_banded((1, 1), self.a, b, check_finite=False)
        if self.native is None:
            self.native = np.array_equal(result.view(np.uint64), reference.view(np.uint64))
            if self.native:
                # Use the same C-contiguous layout from the very first fit.
                return result
        return reference


def slopes(z, values):
    """Compute standalone derivatives. For repeated edits retain a LiveSpline."""
    return LiveSpline(z).slopes(values)
