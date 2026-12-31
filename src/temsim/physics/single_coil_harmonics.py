"""Local solid harmonics of a transverse coil's original Biot-Savart nodes.

This is a vacuum evaluation of the same discrete vector potential and its
analytical curl. The expansions are independent of the drive and particle.
Do not extend them through conductors or clip the axial field tails.
"""
from collections import OrderedDict
from hashlib import sha256
import math
from threading import RLock

import numpy as np
from numba import njit

from .compiled_transverse_coil import transverse_vacuum_domain


_ORDER = 16
# The Legendre expansion of 1/|R-p| is bounded by sum(q**n)/|R| for
# q=|p|/|R|. Bound its differentiated tail by sum(n*(n+1)*q**(n-1))
# per unit 1/|R|². At q <= .07 the omitted gradient is below 1.2e-15
# times the *absolute*, uncancelled winding sum.
_LIMIT = .07
_TILES = OrderedDict()
_LOCK = RLock()


@njit(cache=True, fastmath=False)
def _expand(nodes, weights, centre, scale):
    # R_nm(p) = |p|**n P_n^m(cos(theta)) exp(+im phi).
    # The addition theorem couples R_nm to the conjugate irregular
    # harmonic at each source, weighted by (n-m)!/(n+m)!.
    out = np.zeros((_ORDER+1, _ORDER+1, 6), dtype=np.complex128)
    inv = np.empty(2*_ORDER+2)
    for n in range(1, len(inv)):
        inv[n] = 1./n
    for j in range(len(nodes)):
        x, y, z = nodes[j, 0]/scale, nodes[j, 1]/scale, (nodes[j, 2]-centre)/scale
        inv2 = 1./(x*x+y*y+z*z)
        diagonal = complex(math.sqrt(inv2)/scale, 0.)
        wx, wy, wz = weights[j]
        for m in range(_ORDER+1):
            prev = 0.j
            f = diagonal if m == 0 else 2.*diagonal
            for n in range(m, _ORDER+1):
                out[m, n, 0] += wx*f
                out[m, n, 1] += wy*f
                out[m, n, 2] += wz*f
                prev, f = f, ((2*n+1)*z*f-(n-m)*prev)*(inv2*inv[n+1+m])
            diagonal *= -complex(x, -y)*inv2/(2*(m+1))

    # Differentiate regular solid harmonics algebraically once per tile.
    # For m=0, d_x R_n0 = Re R_(n-1)1 and d_y R_n0 = Im R_(n-1)1.
    for m in range(_ORDER+1):
        for n in range(max(1, m), _ORDER+1):
            ax, ay, az = out[m, n, 0]/scale, out[m, n, 1]/scale, out[m, n, 2]/scale
            if n > m:
                out[m, n-1, 3] -= (n+m)*ay
                out[m, n-1, 4] += (n+m)*ax
            if n > m+1:
                c = 1. if m == 0 else .5
                out[m+1, n-1, 3] -= 1j*c*az
                out[m+1, n-1, 4] -= c*az
                out[m+1, n-1, 5] += c*(ay+1j*ax)
            if m:
                c = -.5*(n+m)*(n+m-1)
                out[m-1, n-1, 3] += 1j*c*az
                out[m-1, n-1, 4] -= c*az
                out[m-1, n-1, 5] += c*(ay-1j*ax)
    return out


@njit(cache=True, fastmath=False)
def _evaluate(point, centre, scale, terms):
    x, y, z = point[0]/scale, point[1]/scale, (point[2]-centre)/scale
    r2 = x*x+y*y+z*z
    value = np.zeros(6)
    diagonal = 1.+0.j
    for m in range(_ORDER+1):
        prev, f = 0.j, diagonal
        for n in range(m, _ORDER+1):
            for k in range(6):
                value[k] += (f*terms[m, n, k]).real
            prev, f = f, ((2*n+1)*z*f-(n+m)*r2*prev)/(n+1-m)
        diagonal *= -(2*m+1)*complex(x, y)
    return value


def unit_sampler(packed, direct):
    """Reuse geometry-only local bases across RK stages and resident launches."""
    nodes, weights, geometry, axis_zero = packed
    if not len(nodes) or not np.isfinite(nodes).all():
        return lambda point: direct(point, packed)
    radius = np.min(np.hypot(nodes[:, 0], nodes[:, 1]))
    low, high = np.min(nodes[:, 2]), np.max(nodes[:, 2])
    if not 1.e-5 <= radius <= 10. or not -1. <= low <= high <= 5. or high-low > 100*radius:
        return lambda point: direct(point, packed)
    key = sha256(nodes)
    key.update(weights)
    identity = key.digest()

    def distance(z):
        return math.hypot(radius, max(low-z, z-high, 0.))

    # Fixed partitions ensure the same numerical result for a point regardless
    # of whether the preceding electron approached it from above or below.
    edges = [-.05]
    while edges[-1] < 4.:
        edges.append(edges[-1]+.114*distance(edges[-1]))
    edges = np.asarray(edges)
    left, right = math.inf, -math.inf
    centre = scale = coeff = None

    def evaluate(point):
        nonlocal left, right, centre, scale, coeff
        x, y, z = point
        if (axis_zero and x == y == 0. or not edges[0] <= z < edges[-1]
                or not transverse_vacuum_domain(point, geometry, 0, len(geometry))):
            return direct(point, packed)
        if not left <= z < right:
            index = int(edges.searchsorted(z, side="right"))
            left, right = edges[index-1], edges[index]
            centre = (left+right)/2
            scale = distance(centre)
            coeff = None
        if not x*x+y*y+(z-centre)**2 <= (_LIMIT*scale)**2:
            return direct(point, packed)
        if coeff is None:
            ident = (identity, centre, scale)
            with _LOCK:
                coeff = _TILES.get(ident)
                if coeff is not None:
                    _TILES.move_to_end(ident)
            if coeff is None:
                candidate = _expand(nodes, weights, centre, scale)
                if not np.isfinite(candidate).all():
                    return direct(point, packed)
                with _LOCK:
                    coeff = _TILES.setdefault(ident, candidate)
                    while len(_TILES) > 2048:
                        _TILES.popitem(last=False)
        value = _evaluate(point, centre, scale, coeff)
        return True, value[:3], value[3:]
    return evaluate
