"""Gun-side all-Z copper fields on a continuously evaluated vacuum expansion.

The position remains a free variable at every adaptive gun step. For transverse
coils all winding nodes are below the same conservative convergence ratio.
Translate their regular solid harmonics into Cartesian polynomials once.
"""

from collections import OrderedDict
from threading import Lock

import numpy as np
from numba import njit

from .coil_axis_grid import _BINOM, _SCALE, _key, _tiles
from .compiled_copper_instrument import pack_copper_instrument_sources
from .single_coil_harmonics import _expand

_STEP = 0.0005
_LO = -0.01
_CACHE = OrderedDict()
_LOCK = Lock()


def _cartesian(terms):
    # R_nm recurrence, stored as powers of x, y, z. Only curl B is needed.
    d = terms.shape[0]
    out = np.zeros((d, d, d, 3))
    diag = np.zeros((d, d, d), dtype=complex)
    diag[0, 0, 0] = 1.0
    for m in range(d):
        prev, p = np.zeros_like(diag), diag
        for n in range(m, d):
            out += p.real[..., None] * terms[m, n, 3:].real - p.imag[..., None] * terms[m, n, 3:].imag
            q = np.zeros_like(p)
            q[:, :, 1:] = (2 * n + 1) * p[:, :, :-1]
            q[2:] -= (n + m) * prev[:-2]
            q[:, 2:] -= (n + m) * prev[:, :-2]
            q[:, :, 2:] -= (n + m) * prev[:, :, :-2]
            prev, p = p, q / (n + 1 - m)
        q = np.zeros_like(diag)
        q[1:] += diag[:-1]
        q[:, 1:] += 1j * diag[:, :-1]
        diag = -(2 * m + 1) * q
    return out


@njit(cache=True, nogil=True)
def _shift(out, start, centers, origin, scale, terms):
    for i in range(len(centers)):
        t = (centers[i] - origin) / scale
        for x in range(11):
            for y in range(11 - x):
                for z in range(6):
                    if x + y + z > 10:
                        break
                    for j in range(3):
                        v = 0.0
                        for k in range(15 - x - y, z - 1, -1):
                            v = t * v + _BINOM[z, k] * terms[x, y, k, j]
                        out[start + i, x, y, z, j] = v / scale ** (x + y + z)


@njit(cache=True, nogil=True)
def _make_round(centers, edges, scale, polys):
    inv = np.empty(len(centers))
    rows = np.empty((len(centers), 34, 13))
    for j in range(len(centers)):
        i = np.searchsorted(edges, centers[j], side="right") - 1
        inv[j] = 1.0 / scale[i]
        t = (centers[j] - 0.5 * (edges[i] + edges[i + 1])) * inv[j]
        for k in range(34):
            for n in range(13):
                v = 0.0
                for p in range(47, k + n - 1, -1):
                    v = v * t + _BINOM[k + n, p] * polys[i, p]
                rows[j, k, n] = v * _BINOM[k, k + n] * _SCALE[k]
    return inv, rows


def pack_gun_table(sources, end_m=0.46):
    pack = pack_copper_instrument_sources(sources)
    if pack is None or len(pack[0]) or not len(pack[3]) or not 0.0 < end_m <= 0.6:
        return None
    return _build(pack, end_m)


def _build(pack, end_m):
    key = (_key(pack), end_m)
    with _LOCK:
        if key in _CACHE:
            _CACHE.move_to_end(key)
            return _CACHE[key]
    centers = _LO + _STEP * (0.5 + np.arange(int(np.ceil((end_m - _LO) / _STEP))))
    geom = pack[3]
    if np.min(np.hypot(geom[:, 0], np.maximum(geom[:, 1] - 0.5 * geom[:, 2] - end_m, 0.0))) < 0.035:
        return None
    inv, rows = _make_round(centers, *_tiles(pack, _LO, end_m, 47, 0.06))
    nodes, weights, geometry, layout = pack[-4:]
    cart = np.zeros((len(centers), 11, 11, 6, 3))
    if len(nodes):
        if (
            np.min(nodes[:, 2]) - end_m < 0.8
            or np.any(layout[:, 4])
            or np.any(geometry[:, 1] < end_m + 0.2)
        ):
            return None
        for begin in range(0, len(centers), 150):
            group = centers[begin : begin + 150]
            mid = 0.5 * (group[0] + group[-1])
            scale = np.min(nodes[:, 2]) - mid
            terms = _cartesian(_expand(nodes, weights, mid, scale))
            _shift(cart, begin, group, mid, scale, terms)
    if not np.isfinite(rows).all() or not np.isfinite(cart).all():
        return None
    data = centers, inv, rows, cart
    with _LOCK:
        _CACHE[key] = data
        while len(_CACHE) > 2:
            _CACHE.popitem(last=False)
    return data


@njit(cache=True, inline="always")
def _near_round(t, s, rows, i):
    # Eight independent Horner chains. Fixed bounds expose parallel
    # instructions without changing a coefficient or arithmetic order.
    a, b, c, d, e, f, g, h = (
        rows[i, 0, 12],
        rows[i, 1, 12],
        rows[i, 2, 12],
        rows[i, 3, 12],
        rows[i, 4, 12],
        rows[i, 5, 12],
        rows[i, 6, 12],
        rows[i, 7, 12],
    )
    for p in range(11, -1, -1):
        a, b = a * t + rows[i, 0, p], b * t + rows[i, 1, p]
        c, d = c * t + rows[i, 2, p], d * t + rows[i, 3, p]
        e, f = e * t + rows[i, 4, p], f * t + rows[i, 5, p]
        g, h = g * t + rows[i, 6, p], h * t + rows[i, 7, p]
    return ((h * s + f) * s + d) * s + b, ((g * s + e) * s + c) * s + a


@njit(cache=True, inline="always")
def _near_transverse(x, y, z, cart, i, j):
    # The same degree-five triangular sum as the general winding evaluation.
    u = cart[i, 5, 0, 0, j]
    v = cart[i, 4, 0, 0, j] + (z * cart[i, 4, 0, 1, j])
    u = x * u + (y * cart[i, 4, 1, 0, j] + v)
    for a in range(3, -1, -1):
        v = 0.0
        for b in range(5 - a, -1, -1):
            h = cart[i, a, b, 5 - a - b, j]
            for c in range(4 - a - b, -1, -1):
                h = z * h + cart[i, a, b, c, j]
            v = y * v + h
        u = x * u + v
    return u


@njit(cache=True, nogil=True)
def gun_table_field(x, y, z, centers, inv, rows, cart):
    i = int((z - _LO) / _STEP)
    r2 = x * x + y * y
    if not (_LO <= z and 0 <= i < len(centers) and r2 <= 0.008**2):
        return False, 0.0, 0.0, 0.0
    dz = z - centers[i]
    s = r2 * inv[i] * inv[i]
    t = dz * inv[i]
    if not s < 0.18**2:
        return False, 0.0, 0.0, 0.0
    if s < 1.0e-5 and r2 < 1.0e-7:
        radial, axial = _near_round(t, s, rows, i)
        radial *= inv[i]
        return (
            True,
            x * radial + _near_transverse(x, y, dz, cart, i, 0),
            y * radial + _near_transverse(x, y, dz, cart, i, 1),
            axial + _near_transverse(x, y, dz, cart, i, 2),
        )
    last = 8 if s < 1.0e-5 else 12 if s < 1.0e-4 else 16 if s < 0.001 else 22 if s < 0.01 else 34
    radial = axial = 0.0
    for k in range(last - 2, -1, -2):
        v, w = 0.0, 0.0
        for p in range(12, -1, -1):
            v = v * t + rows[i, k, p]
            w = w * t + rows[i, k + 1, p]
        radial = radial * s + w
        axial = axial * s + v
    radial *= inv[i]
    # The nearest transverse winding is >=0.8 m away. Account for all
    # three coordinates when choosing the radial order.
    degree = 5 if r2 < 1.0e-7 else 7 if r2 < 2.0e-6 else 10
    bx = by = bz = 0.0
    for a in range(degree, -1, -1):
        vx = vy = vz = 0.0
        for b in range(degree - a, -1, -1):
            hx = hy = hz = 0.0
            for c in range(min(5, degree - a - b), -1, -1):
                hx = dz * hx + cart[i, a, b, c, 0]
                hy = dz * hy + cart[i, a, b, c, 1]
                hz = dz * hz + cart[i, a, b, c, 2]
            vx, vy, vz = y * vx + hx, y * vy + hy, y * vz + hz
        bx, by, bz = x * bx + vx, x * by + vy, x * bz + vz
    return True, x * radial + bx, y * radial + by, axial + bz
