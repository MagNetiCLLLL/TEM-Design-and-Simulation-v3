"""Differentiate a completed column RK4 step sequence at fixed source and stops.

Only the tangent states advance here. Each force and its local derivatives use
the four nominal stages recorded by the live transport, including the distinct
second and third states at the same axial half step.
"""

from math import sqrt
from operator import index

import numpy as np
from numba import njit, prange

from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.joint_fem_column import axis_slopes, derivative, polar_field


@njit(cache=True)
def _local_jacobian(x, y, tx, ty, node, energy, phi0, field, scales, ep, r2, factor,
                    slopes, inner, jac):
    # Only differentiate the two slope equations. The other rows of df/dp
    # are exactly (0,0,1,0) and (0,0,0,1). Step sizes are in metres and
    # dimensionless slope respectively, independent of coil amplitudes.
    for k in range(4):
        h = 6.e-6 * scales[1] if k < 2 else 6.e-6
        dx, dy = (h if k == 0 else 0.), (h if k == 1 else 0.)
        dtx, dty = (h if k == 2 else 0.), (h if k == 3 else 0.)
        plus = derivative((x+dx, y+dy, tx+dtx, ty+dty), node, energy, phi0,
                          field, scales, ep, r2, factor, True, slopes, inner)
        minus = derivative((x-dx, y-dy, tx-dtx, ty-dty), node, energy, phi0,
                           field, scales, ep, r2, factor, True, slopes, inner)
        jac[0, k] = (plus[2] - minus[2]) / (2*h)
        jac[1, k] = (plus[3] - minus[3]) / (2*h)


@njit(parallel=True, nogil=True, cache=True)
def _integrate(stages, z, kinetic_ev, phi0, field, scales, ep, r2, factor,
               slopes, inner, bounds, response, radial, taylor, first):
    n = len(bounds)
    result = np.zeros((len(stages), 4, n))
    for ray in prange(len(stages)):
        tangent = result[ray]
        jac = np.empty((2, 4))
        previous = np.zeros((4, n))
        weighted = np.empty((4, n))
        energy, potential = kinetic_ev[ray], phi0[ray]
        for i in range(first, len(z)-1):
            h = z[i+1] - z[i]
            for stage in range(4):
                node = 2*i + (stage+1)//2
                step = 0. if stage == 0 else h if stage == 3 else .5*h
                weight = h/6. if stage == 0 or stage == 3 else h/3.
                x, y, tx, ty = stages[ray, i, stage]
                _local_jacobian(x, y, tx, ty, node, energy, potential, field, scales,
                                ep, r2, factor, slopes, inner, jac)
                # The magnetic force is linear in B at a fixed stage. The
                # current forcing contains no copy of the electric force.
                s = x*x + y*y
                radius = sqrt(s)
                j = min(len(r2)-2, max(0, np.searchsorted(r2, s, side="right")-1))
                kin = energy + (ep[node, j, 0] + (s-r2[j])*ep[node, j, 1] - potential)
                magnetic = factor*sqrt(1. + tx*tx + ty*ty)/sqrt(kin*(kin + 2.*REST_EV))
                for coil in range(n):
                    # Stage sensitivity = input tangent + RK coefficient
                    # times the previous derivative. Keep the input fixed
                    # until all four weighted derivatives have been added.
                    a = tangent[0, coil] + step*previous[0, coil]
                    b = tangent[1, coil] + step*previous[1, coil]
                    c = tangent[2, coil] + step*previous[2, coil]
                    d = tangent[3, coil] + step*previous[3, coil]
                    fx = jac[0, 0]*a + jac[0, 1]*b + jac[0, 2]*c + jac[0, 3]*d
                    fy = jac[1, 0]*a + jac[1, 1]*b + jac[1, 2]*c + jac[1, 3]*d
                    if bounds[coil, 0] <= node < bounds[coil, 1]:
                        local = node - bounds[coil, 0] + bounds[coil, 2]
                        bx, by, bz = polar_field(x, y, radius, local, response, scales,
                                                 radial, taylor)
                        fx += magnetic*(ty*bz - (1.+tx*tx)*by + tx*ty*bx)
                        fy += magnetic*((1.+ty*ty)*bx - tx*bz - tx*ty*by)
                    previous[0, coil], previous[1, coil] = c, d
                    previous[2, coil], previous[3, coil] = fx, fy
                    for k in range(4):
                        value = weight*previous[k, coil]
                        if stage == 0:
                            weighted[k, coil] = value
                        else:
                            weighted[k, coil] += value
                        if stage == 3:
                            tangent[k, coil] += weighted[k, coil]
    return result


def _response_blocks(responses, limit=512 * 2**20):
    """Limit temporary packing memory without splitting a coil's support."""
    first, size = 0, 0
    for i, (_, magnetic, inner) in enumerate(responses):
        cost = magnetic.nbytes + inner.nbytes
        if i > first and size + cost > limit:
            yield first, i
            first, size = i, 0
        size += cost
    if first < len(responses):
        yield first, len(responses)


def landing_jacobian(stages, z, kinetic_ev, phi0, field, scales, ep, r2, factor, responses):
    """Return d(x, y, dx/dz, dy/dz)/dI in m/A and 1/A, by ray and coil.

    A response is (first half-grid index, B per ampere, inner coefficients).
    The derivative is conditional on the selected rays reaching the endpoint.
    It does not differentiate the discontinuous decision to intercept a ray.
    """
    stages = np.asarray(stages)
    z, kinetic_ev, phi0, scales, r2 = (
        np.asarray(a, dtype=float) for a in (z, kinetic_ev, phi0, scales, r2))
    nodes = 2*len(z)-1
    if (z.ndim != 1 or len(z) < 2 or not np.all(np.diff(z) > 0.)
            or stages.ndim != 4 or stages.shape[1:] != (len(z)-1, 4, 4)
            or kinetic_ev.shape != (len(stages),) or phi0.shape != kinetic_ev.shape):
        raise ValueError("Expected four recorded RK4 states per step and one energy and potential per ray")
    if (field.ndim != 4 or field.shape[:2] != (nodes, len(scales)) or field.shape[3] != 3
            or field.shape[2] < 4 or len(scales) < 4 or scales[0] != 0. or scales[1] <= 0.
            or len(r2) < 2 or ep.shape != (nodes, len(r2)-1, 4)):
        raise ValueError("Landing derivatives require aligned polar and electric RK tables")
    if not len(responses) or not len(stages):
        return np.zeros((len(stages), 4, len(responses)))
    # Flat arrays let the parallel kernel address uneven coil supports
    # without passing nested array tuples through the parallel loop.
    bounds = np.empty((len(responses), 3), dtype=np.int64)
    offset = 0
    empty = np.empty((0, 2, 3))
    for i, (start, local, taylor) in enumerate(responses):
        start = index(start)
        if (start < 0 or not len(local) or start+len(local) > nodes
                or local.shape[1:] != field.shape[1:]
                or taylor.shape != (len(local) if field.shape[2] >= 12 else 0, 21, 3)):
            raise ValueError(f"Invalid magnetic response window for coil {i}")
        bounds[i] = start, start+len(local), offset
        offset += len(local)
    inner = inner_coefficients(field)
    slopes = empty if len(inner) else axis_slopes(field)
    result = np.empty((len(stages), 4, len(responses)))
    # Each current derivative uses the same live stages and baseline field.
    # Only the independent inhomogeneous terms are grouped by winding.
    for lo, hi in _response_blocks(responses):
        windows = bounds[lo:hi].copy()
        windows[:, 2] -= bounds[lo, 2]
        if hi == lo + 1:
            _, response, taylor = responses[lo]
        else:
            response = np.concatenate([row[1] for row in responses[lo:hi]])
            taylor = np.concatenate([row[2] for row in responses[lo:hi]])
        radial = empty if len(taylor) else axis_slopes(response)
        # A full node also contributes to stage four of the preceding step.
        first = max(0, (int(windows[:, 0].min())-1)//2)
        result[:, :, lo:hi] = _integrate(
            stages, z, kinetic_ev, phi0, field, scales, ep, r2, float(factor),
            slopes, inner, windows, response, radial, taylor, first)
        del response, radial, taylor
    if not np.isfinite(result).all():
        raise ValueError("Non-finite landing derivative in the selected stage history")
    return result
