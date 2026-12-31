"""Exact-Z RK stage coefficients for the original order-16 vacuum expansions.

On a single smooth raster line every winding current is affine in time.
Collect the full regular solid harmonics by powers of x+iy and x²+y² at
each actual integration plane. No axial interpolation, resampling, dropped
terms, drive freezing or phase-space interpolation enters this calculation.
"""

from dataclasses import replace
from functools import lru_cache
from math import factorial, hypot

import numpy as np
from numba import njit, prange

from .compiled_transverse_coil import pack_transverse_potential
from .dynamic_transverse_coil import DynamicTransverseCoilPotential
from .single_coil_harmonics import _expand, _ORDER, _LIMIT


_WIDTH = (_ORDER+1)*(_ORDER+2)//2


@njit(cache=True, parallel=True, nogil=True)
def _tile_sums(nodes, weights, centres, scales):
    sums = np.empty((len(centres), _ORDER+1, _ORDER+1, 6), dtype=np.complex128)
    for i in prange(len(centres)):
        sums[i] = _expand(nodes, weights, centres[i], scales[i])
    return sums


def _powers():
    # R_nm = (-1)^m (x+iy)^m sum_k (-1)^k (n+m)! s^k z^(n-m-2k)
    #                 / ((n-m-2k)! k! (k+m)! 2^(2k+m))   with s = x²+y²
    table = []
    for m in range(_ORDER+1):
        for k in range((_ORDER-m)//2+1):
            for part in range(1 if m == 0 else 2):
                table.append((m, k, part))
    return table


_INDICES = _powers()


@lru_cache(maxsize=1)
def _factors():
    factors = np.zeros((_WIDTH, _ORDER+1))
    for j, (m, k, part) in enumerate(_INDICES):
        for n in range(m+2*k, _ORDER+1):
            factors[j, n] = ((-1)**(m+k+part)*factorial(n+m)
                             / (factorial(n-m-2*k)*factorial(k)*factorial(k+m)*2**(2*k+m)))
    return np.asarray(_INDICES), factors


@njit(cache=True, nogil=True)
def _convert(sums, scales, currents, rates, indices, factors):
    # Each channel is carried through its original local vector-potential
    # series and analytic curl before summing drives. Last three columns
    # are dA/dt, used for both electric field and mechanical work.
    out = np.zeros((len(scales), _WIDTH, _ORDER+1, 9))
    for h in range(len(scales)):
        for j in range(_WIDTH):
            m, k, part = indices[j]
            d = m+2*k
            for n in range(d, _ORDER+1):
                scale = factors[j, n] / scales[h]**d
                for u in range(len(currents)):
                    for c in range(3):
                        b = sums[u, h, m, n, c+3]
                        a = sums[u, h, m, n, c]
                        value = scale*(b.real if part == 0 else b.imag)
                        out[h, j, n-d, c] += value*currents[u]
                        out[h, j, n-d, c+3] += value*rates[u]
                        out[h, j, n-d, c+6] += scale*(a.real if part == 0 else a.imag)*rates[u]
    return out


@njit(cache=True, parallel=True, nogil=True)
def _accumulate(query, rows, centres, scales, coeff, indices, bound, out):
    for i in prange(len(query)):
        tile = rows[i]
        z = query[i]-centres[tile]
        bound[i] = min(bound[i], (_LIMIT*scales[tile])**2-z*z)
        z /= scales[tile]
        for j in range(_WIDTH):
            degree = _ORDER-indices[j, 0]-2*indices[j, 1]
            for c in range(9):
                v = coeff[tile, j, degree, c]
                for n in range(degree-1, -1, -1):
                    v = z*v+coeff[tile, j, n, c]
                out[i, j, c] += v


@njit(cache=True, nogil=True)
def dynamic_field(x, y, dt, coeff):
    """Return B and dA/dt for an admitted point on one exact axial plane."""
    s = x*x+y*y
    bx = by = bz = dx = dy = dz = ax = ay = az = 0.
    real, imag = 1., 0.
    i = 0
    for m in range(_ORDER+1):
        u, v = real, imag
        for k in range((_ORDER-m)//2+1):
            for part in range(1 if m == 0 else 2):
                f = u if part == 0 else v
                bx += f*coeff[i, 0]
                by += f*coeff[i, 1]
                bz += f*coeff[i, 2]
                dx += f*coeff[i, 3]
                dy += f*coeff[i, 4]
                dz += f*coeff[i, 5]
                ax += f*coeff[i, 6]
                ay += f*coeff[i, 7]
                az += f*coeff[i, 8]
                i += 1
            u *= s
            v *= s
        real, imag = x*real-y*imag, y*real+x*imag
    return bx+dt*dx, by+dt*dy, bz+dt*dz, ax, ay, az


def raster_interval(snapshot, time):
    low, high = -np.inf, np.inf
    for coil in snapshot.dynamic_coils:
        if type(coil) is not DynamicTransverseCoilPotential or len(coil.drives) != 1:
            return None
        drive, = coil.drives
        if drive.kind != "raster":
            return None
        _, a, b = drive._line_interval(time)
        low, high = max(low, float(a)), min(high, float(b))
    return (low, high) if low < time < high else None


def dynamic_grid(snapshot, query, origin, bore):
    """Build all winding terms and an inner-vacuum validity radius per plane."""
    result = np.zeros((len(query), _WIDTH, 9))
    bound = np.full(len(query), bore*bore)
    for coil in snapshot.dynamic_coils:
        currents, rates, _ = coil.coefficients(np.array([origin]))
        packed = [pack_transverse_potential(replace(coil.base, currents_a=v)) for v in ((1., 0.), (0., 1.))]
        if any(term is None or term[3] or not len(term[0]) for term in packed):
            return None
        for u, (nodes, weights, geometry, _) in enumerate(packed):
            # Cylindrical and rectangular packs both exclude the axial bore.
            inner = np.where(geometry[:, 0] == 1, geometry[:, 4], geometry[:, 6])
            if np.min(inner) <= 1.e-6:
                return None
            bound = np.minimum(bound, (np.min(inner)-1.e-10)**2)
            radius = np.min(np.hypot(nodes[:, 0], nodes[:, 1]))
            low, high = np.min(nodes[:, 2]), np.max(nodes[:, 2])
            if not 1.e-5 <= radius <= 10. or not -1. <= low <= high <= 5. or high-low > 100*radius:
                return None

            def distance(z):
                return hypot(radius, max(low-z, z-high, 0.))

            edges = [-.05]
            while edges[-1] < 4.:
                edges.append(edges[-1]+.114*distance(edges[-1]))
            edges = np.asarray(edges)
            tiles, rows = np.unique(edges.searchsorted(query, side="right"), return_inverse=True)
            if tiles[0] == 0 or tiles[-1] >= len(edges):
                return None
            centres = (edges[tiles-1]+edges[tiles])/2.
            scales = np.array([distance(z) for z in centres])
            sums = _tile_sums(nodes, weights, centres, scales)
            indices, factors = _factors()
            terms = _convert(sums[None], scales, currents[0, u:u+1], rates[0, u:u+1], indices, factors)
            _accumulate(query, rows, centres, scales, terms, indices, bound, result)
    if np.min(bound) <= 0 or not np.isfinite(result).all():
        return None
    return bound, result
