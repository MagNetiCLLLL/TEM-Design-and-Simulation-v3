"""Evaluate annular vacuum fields at the actual RK stages, including every winding.

For each quadrature loop, expand (1+2*u*t+v*t**2)**(-3/2) about an
on-axis centre using the generating function recurrence.  Coordinate t is
scaled by the distance to the nearest pack. The coefficient of order n is
bounded by (n+1)(n+2)/2 times the unsigned axial amplitude. Translation
to the requested z uses the binomial theorem, followed by the regular
axisymmetric vacuum solution. No RK location or integration step is moved.
"""
from collections import OrderedDict
from hashlib import sha256
from threading import Lock
from math import comb, hypot

import numpy as np
from numba import njit

_ORDER = 80
_BINOM = np.zeros((_ORDER+1, _ORDER+1))
for _n in range(_ORDER+1):
    for _k in range(_n+1):
        _BINOM[_k, _n] = comb(_n, _k)
_SCALE = np.empty(_ORDER)
for _n in range(_ORDER//2):
    _f = (-.25)**_n*comb(2*_n, _n)
    _SCALE[2*_n] = _f
    _SCALE[2*_n+1] = -_f*(2*_n+1)/(2*_n+2)
_CACHE = OrderedDict()
_LOCK = Lock()


@njit(cache=True, nogil=True)
def _coeff(radii, centres, factors, z, scale, degree):
    sums = np.zeros(degree+1)
    lost = np.zeros(degree+1)
    for j in range(len(radii)):
        a = radii[j]
        delta = z-centres[j]
        inv = 1./(a*a + delta*delta)
        u, v = delta*scale*inv, scale*scale*inv
        prev, cur = 0., factors[j]*(a*a*inv)**1.5
        for k in range(degree+1):
            value = cur-lost[k]
            total = sums[k]+value
            lost[k] = (total-sums[k])-value
            sums[k] = total
            prev, cur = cur, -((2*k+3)*u*cur+(k+2)*v*prev)/(k+1)
    return sums


def _tiles(pack, lower, upper, degree, step):
    geom, radii, centres, factors = pack[3], *pack[5:8]
    if (not len(geom) or not len(radii) or np.any(radii < 1.e-6)
            or np.any(radii > 10.) or not np.isfinite(factors).all()):
        raise ValueError("Unsupported annular source geometry")
    def distance(z):
        return np.min(np.hypot(geom[:, 0], np.maximum(0., np.abs(z-geom[:, 1])-geom[:, 2]/2)))
    edges, scales, terms = [float(lower)], [], []
    while edges[-1] <= upper:
        right = edges[-1]+step*distance(edges[-1])
        mid = .5*(edges[-1]+right)
        scale = distance(mid)
        if not np.isfinite(scale) or scale < 1.e-6 or len(edges)>50000:
            raise ValueError("Unsupported extent for axial field series")
        edges.append(right)
        scales.append(scale)
        terms.append(_coeff(radii, centres, factors, mid, scale, degree))
    return np.array(edges), np.array(scales), np.array(terms)


@njit(cache=True, nogil=True)
def _translate(series, t, k, last):
    v = 0.
    for n in range(last, k-1, -1):
        v = v*t+_BINOM[k, n]*series[n]
    return v*_SCALE[k]


@njit(cache=True, nogil=True)
def _grid(z, edges, scales, polys):
    grid = np.empty((len(z), _ORDER))
    inv = np.empty(len(z))
    for j in range(len(z)):
        i = np.searchsorted(edges, z[j], side='right')-1
        inv[j] = 1./scales[i]
        t = (z[j]-.5*(edges[i]+edges[i+1]))*inv[j]
        for k in range(_ORDER):
            grid[j, k] = _translate(polys[i], t, k, _ORDER-1)
    return inv, grid


def _key(arrays):
    digest = sha256()
    for a in arrays:
        digest.update(str((a.shape,a.dtype)).encode())
        digest.update(np.ascontiguousarray(a))
    return digest.digest()


def axis_grid(copper, z_m):
    """Keep four private grids, keyed by physical loops and exact query coordinates."""
    z = np.ascontiguousarray(z_m, dtype=float)
    if not z.ndim == 1 or not len(z) or not np.isfinite(z).all():
        raise ValueError("Expected finite axial coordinates")
    key = _key((z, *copper[3:8]))
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    table = _grid(z, *_tiles(copper, z.min(), z.max(), _ORDER-1, .06))
    if not np.isfinite(table[1]).all():
        raise ValueError("Non-finite annular vacuum expansion")
    with _LOCK:
        _CACHE[key] = table
        while len(_CACHE)>4:
            _CACHE.popitem(last=False)
    return table


@njit(cache=True, nogil=True)
def axis_b(x, y, index, grid):
    inv = grid[0][index]
    s = (x*x+y*y)*inv*inv
    # Upper bounds on |dz|+r in local units are .041, .132, .282
    # and .482 respectively. At each cutoff the remaining absolute tail
    # is below 1e-16 times the unsigned loop sum.
    if not s <= .45**2:
        return False, 0., 0., 0.
    last = 16 if s<.01**2 else 26 if s<.10**2 else 40 if s<.25**2 else 80
    bz = radial = 0.
    for k in range(last-2, -1, -2):
        bz = bz*s+grid[1][index, k]
        radial = radial*s+grid[1][index, k+1]
    radial *= inv
    return True, x*radial, y*radial, bz
