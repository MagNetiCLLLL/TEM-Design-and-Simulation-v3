"""Batch the inner Taylor branch of the polar RK4 column solver.

Only the pure magnetic case is specialized. Any ray that leaves the
inner Taylor disk, including at a half step, is replayed in full from
its original state by the general solver. The compact path layout,
observation order, physical aperture checks and lost endpoints match
joint_fem_column._trace_column.
"""

from math import sqrt

import numpy as np
from numba import njit, prange

from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.fem_inner_vector import vector_plane
from temsim.physics.joint_fem_column import _trace_column, advance


_BLOCK = 128
_REPLAY = -3


@njit(inline="always")
def _component(x, y, g, k):
    # Unroll _inner_value without reassociating its rows. Coefficient
    # (i, j) has index (i+j)*(i+j+1)//2 + i. No fast-math contractions.
    q = g[15, k]
    q = q*y + (g[16, k]*x + g[10, k])
    q = q*y + ((g[17, k]*x + g[11, k])*x + g[6, k])
    q = q*y + (((g[18, k]*x + g[12, k])*x + g[7, k])*x + g[3, k])
    q = q*y + ((((g[19, k]*x + g[13, k])*x + g[8, k])*x + g[4, k])*x + g[1, k])
    return q*y + (((((g[20, k]*x + g[14, k])*x + g[9, k])*x + g[5, k])*x + g[2, k])*x + g[0, k])


@njit(inline="always")
def _magnetic(p, g, diameter, factor, pc):
    x, y, tx, ty = p
    u, v = x/diameter, y/diameter
    bx = _component(u, v, g, 0)
    by = _component(u, v, g, 1)
    bz = _component(u, v, g, 2)
    norm2 = 1. + tx*tx + ty*ty
    magnetic = factor * sqrt(norm2) / pc
    return (tx, ty, magnetic*(ty*bz - (1. + tx*tx)*by + tx*ty*bx),
            magnetic*((1. + ty*ty)*bx - tx*bz - tx*ty*by))


@njit(inline="always")
def _radius2(p):
    return p[0]*p[0] + p[1]*p[1]


@njit(error_model="numpy")
def _plane(work, n, start, mid, end, h, cell, factor, aperture2):
    """Share one set of three Taylor tables between all currently live rays."""
    diameter = 2.*cell
    for j in range(n):
        p = work[0, j], work[1, j], work[2, j], work[3, j]
        pc = work[4, j]
        a = _magnetic(p, start, diameter, factor, pc)
        p2 = advance(p, a, h/2.)
        b = _magnetic(p2, mid, diameter, factor, pc)
        p3 = advance(p, b, h/2.)
        c = _magnetic(p3, mid, diameter, factor, pc)
        p4 = advance(p, c, h)
        d = _magnetic(p4, end, diameter, factor, pc)
        nxt = advance(advance(advance(advance(p, a, h/6.), b, h/3.), c, h/3.), d, h/6.)
        ends = max(_radius2(p), _radius2(nxt))
        swept = max(ends, _radius2(p2), _radius2(p3), _radius2(p4))
        work[0, j], work[1, j], work[2, j], work[3, j] = nxt
        # The closed inner disk is inside both tabulated field domains.
        # Check it before accepting even an intercepted step.
        work[5, j] = (1. if ends > aperture2 else 0.) if (
            sqrt(swept)/cell <= 1.15 and np.isfinite(sum(nxt))) else -1.


@njit(parallel=True, nogil=True, cache=True)
def _batch(initial, energies, z, aperture2, observations, cell, factor, inner, vector):
    # A dispatcher argument gets a different Numba cache key in every new
    # worker. Pass a plain boolean and keep the compiled callees static.
    paths = np.full((len(initial), len(observations), 2), np.nan, np.float32)
    endpoint = initial.copy()
    loss = np.full(len(initial), -1)
    # Four independent packets let 64 live paths occupy four workers.
    # Both widths retain complete SIMD lanes and use the same cached kernel.
    packet = 16 if len(initial) <= 64 else _BLOCK
    for block in prange((len(initial)+packet-1)//packet):
        start = block*packet
        n = min(packet, len(initial)-start)
        work = np.empty((6, packet))
        # The vector kernel reads full packets. Reserve lanes in a
        # partially occupied final block need finite states and momentum.
        if n < packet:
            for j in range(n, packet):
                for k in range(4):
                    work[k, j] = 0.
                work[4, j] = 1.
        ids = np.empty(packet, np.int64)
        for j in range(n):
            ray = start+j
            ids[j] = ray
            for k in range(4):
                work[k, j] = initial[ray, k]
            e = energies[ray]
            work[4, j] = sqrt(e*(e+2.*REST_EV))
        obs = 0
        for i in range(len(z)-1):
            if i == observations[obs]:
                for j in range(n):
                    paths[ids[j], obs, 0] = work[0, j]
                    paths[ids[j], obs, 1] = work[1, j]
                obs += 1
            if vector:
                vector_plane(work, n, inner[2*i], inner[2*i+1], inner[2*i+2],
                             z[i+1]-z[i], cell, factor, aperture2[i])
            else:
                _plane(work, n, inner[2*i], inner[2*i+1], inner[2*i+2],
                       z[i+1]-z[i], cell, factor, aperture2[i])
            # Swap the last live ray into each vacated slot. Original IDs
            # remain authoritative for histories and the return arrays.
            j = 0
            while j < n:
                flag = work[5, j]
                if flag == 0.:
                    j += 1
                else:
                    loss[ids[j]] = i if flag > 0. else _REPLAY
                    n -= 1
                    ids[j] = ids[n]
                    for k in range(6):
                        work[k, j] = work[k, n]
            if n == 0:
                break
        for j in range(n):
            ray = ids[j]
            for k in range(4):
                endpoint[ray, k] = work[k, j]
            paths[ray, -1, 0] = work[0, j]
            paths[ray, -1, 1] = work[1, j]
    return endpoint, loss, paths


def trace_batch(initial, energies, z, aperture, observations, fields, scales, ep, r2, factor, polar,
                contacts, inner, *, vector=False):
    """Use the inner branch only for pure magnetic, double precision polar inputs."""
    args = (z, aperture, observations, fields, scales, ep, r2, factor, polar, contacts, inner)
    if (not polar or contacts is not None or len(z) < 2 or len(scales) < 4
            or not 0. < scales[1] < scales[-1]/1.2 or len(r2) < 2 or r2[0] != 0.
            or r2[-1] <= (1.2*scales[1])**2 or not np.all(np.diff(r2) > 0.)
            or inner.shape != (2*len(z)-1, 21, 3) or len(aperture) != len(z)-1
            or not len(observations) or observations[-1] != len(z)-1
            or any(a.dtype != np.float64 for a in (initial, energies, z, aperture, scales, inner))
            or not np.all(np.isfinite(energies) & (energies > 0.)) or np.any(ep)):
        return _trace_column(initial, energies, *args)
    use_vector = False
    if (vector and inner.flags.c_contiguous and inner.flags.aligned
            and isinstance(factor, (float, np.float64))):
        from llvmlite.binding import get_host_cpu_features
        use_vector = bool(get_host_cpu_features().get("avx512f", False))
    endpoint, loss, paths = _batch(initial, energies, z, aperture*aperture, observations,
                                   scales[1], np.float64(factor), np.ascontiguousarray(inner), use_vector)
    retry = np.flatnonzero(loss == _REPLAY)
    if len(retry):
        endpoint[retry], loss[retry], paths[retry] = _trace_column(initial[retry], energies[retry], *args)
    return endpoint, loss, paths
