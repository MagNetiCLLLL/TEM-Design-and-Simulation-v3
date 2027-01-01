"""Numerical bounds for paraxial round-lens imaging in the installed copper column.

The entrance field includes the upstream windings. Four independent series
currents are free, or five if the shared objective is included. The calculation
encloses the same annular quadrature loops as the editor. Axial bins are used
only to bound the on-axis coefficient. They do not alter the ray or FEM mesh.

This is a floating-point engineering exclusion with guard margins, not a
formally rounded proof or a bound on an arbitrary non-axisymmetric instrument.
"""
import numpy as np
from numba import njit
from scipy.constants import mu_0

from tools.nanoprobe_total_field.diagnose_coil_waists import OBJECTIVE, PROJECTORS, larmor_factor


def rate_enclosure(owners, edges_mm, kv, adjustable):
    """Bound k(z) = e Bz/(2 p) in rad/mm on closed axial intervals.

    Each positive circular-loop kernel increases as |z − z0| decreases.
    Extremize it before summation. The fixed term includes the actual drives
    of all other lenses. Adjustable terms are per signed series ampere.
    """
    edges = np.asarray(edges_mm, dtype=float)*1.e-3
    if edges.ndim != 1 or len(edges) < 3 or not np.all(np.diff(edges) > 0.):
        raise ValueError("Expected increasing finite axial edges")
    if len(set(adjustable)) != len(adjustable) or not set(adjustable) <= set(owners):
        raise ValueError("Missing or duplicate adjustable lens")
    lower = np.zeros((len(edges)-1, len(adjustable)+1))
    upper = np.zeros_like(lower)
    factor = .5 * mu_0 * larmor_factor(kv)
    for key, owner in owners.items():
        j, drive = 0, 1.
        if key in adjustable:
            j = 1 + adjustable.index(key)
            drive = owner.provenance["winding_current_definition"]["current_a"]
            if not drive:
                raise ValueError(f"Cannot normalize {key} at zero current")
        for pack in owner.coils:
            reg = pack.registration
            if np.any(reg.origin_array_m[:2]) or not np.array_equal(reg.rotation_array, np.eye(3)):
                raise ValueError("This rotationally symmetric estimate requires centered windings")
            radius, z0, amps = np.asarray(pack._loops).T
            # The box corners and exterior-current test below both rely on
            # nonnegative kernels per master ampere. Signed fixed fields
            # still use the loop-wise min/max enclosure without this restriction.
            if j and np.any(amps/drive < 0.):
                raise ValueError(f"{key}: magnification bound does not support reversed groups "
                                 "on adjustable windings. Omit --bound and --vary-objective "
                                 "to measure the actual relay.")
            offsets = edges[:, None] - (z0 + reg.origin_array_m[2])
            start, end = offsets[:-1], offsets[1:]
            far = np.maximum(-start, end)
            near = np.maximum(0., np.maximum(start, -end))
            coeff = (factor/drive) * amps * radius**2
            a = coeff / (radius**2 + far**2)**1.5
            b = coeff / (radius**2 + near**2)**1.5
            lower[:, j] += np.minimum(a, b).sum(axis=1)
            upper[:, j] += np.maximum(a, b).sum(axis=1)
    if (np.any(lower[:, 1:] < 0.) or np.any(lower > upper)
            or not (np.isfinite(lower).all() and np.isfinite(upper).all())):
        raise ValueError("Expected nonnegative unit-current kernels and finite bounds")
    # Outward margins in rad/mm or rad/mm/A, well above quadrature summation noise.
    lower -= 1.e-12
    upper += 1.e-12
    lower[:, 1:] = np.maximum(lower[:, 1:], 0.)
    return lower, upper


@njit(cache=True)
def _crossings(lower, widths):
    """Count five strict interior zeros of a comparison solution if present.

    The reference solution starts at B = 0, D = 1. Each slab propagates it
    exactly at constant nonnegative rate. Sturm comparison then gives at least
    this many zeros for every ray-transfer B with k² above this lower profile.
    Omit the entire last slab so an image at the receiver is never counted.
    """
    b, d, n = 0., 1., 0
    for i in range(len(widths)-1):
        rate = lower[i]*(1.-1.e-8)
        angle = rate * widths[i]
        if rate > 0.:
            # A whole half-turn contains one zero. The common sign of b,d
            # can be dropped when propagating the remainder.
            n += int(angle / np.pi)
            angle %= np.pi
            c, s = np.cos(angle), np.sin(angle)
            drift = s / rate
        else:
            c, s, drift = 1., 0., widths[i]
        after = c*b + drift*d
        if b*after < 0.:
            n += 1
        b, d = after, c*d-rate*s*b
        if n >= 5:
            break
    return n


@njit(cache=True)
def _log_gain(lower, upper, widths, scales, log_steps, limit):
    """Bound |A| using a piecewise choice of norm ||(x, x'/s)||.

    For x'' + k² x = 0, log norm growth per mm is at most
    |s - k²/s|/2 from the largest eigenvalue of the symmetric part.
    A change of scale from u to s costs max(0, log(u/s)). Dynamic
    programming minimizes the accumulated upper bound over these choices.
    x = 1 and x' = 0 have unit norm for every starting scale.
    """
    n = len(scales)
    costs = np.zeros(n)
    for i in range(len(widths)):
        a, b = lower[i]**2, upper[i]**2
        # Minimize over all previous scales with two linear passes.
        for j in range(n-2, -1, -1):
            costs[j] = min(costs[j], costs[j+1]+log_steps[j])
        for j in range(1, n):
            costs[j] = min(costs[j], costs[j-1])
        for j, s in enumerate(scales):
            costs[j] += .5*widths[i]*max(abs(s-a/s), abs(s-b/s))
        if np.min(costs) > limit:
            return np.inf
    return np.min(costs)


@njit(cache=True)
def _boxes(lo, hi, widths, scales, log_steps, cap, limit, resolution):
    """Bisect the largest dimension until each box has a bound or too many roots."""
    variables = lo.shape[1]-1
    centers = [np.zeros(variables)]
    sizes = [np.full(variables, cap)]
    lower = np.empty(len(widths))
    upper = np.empty(len(widths))
    visited = pruned = 0
    worst = 0.
    while centers:
        mid = centers.pop()
        radius = sizes.pop()
        visited += 1
        for i in range(len(widths)):
            a, b = lo[i, 0], hi[i, 0]
            for j in range(variables):
                left, right = mid[j]-radius[j], mid[j]+radius[j]
                a += left * (lo[i, j+1] if left > 0. else hi[i, j+1])
                b += right * (hi[i, j+1] if right > 0. else lo[i, j+1])
            lower[i] = max(0., a, -b)
            upper[i] = max(b, -a)
        if _crossings(lower, widths) >= 5:
            pruned += 1
            continue
        ub = _log_gain(lower, upper, widths, scales, log_steps, limit)
        if ub <= limit or np.max(radius) <= resolution:
            if not np.isfinite(ub):
                ub = _log_gain(lower, upper, widths, scales, log_steps, np.inf)
            worst = max(worst, ub)
            continue
        j = np.argmax(radius)
        half = radius.copy()
        half[j] *= .5
        pos, neg = mid.copy(), mid.copy()
        pos[j] += half[j]
        neg[j] -= half[j]
        centers.append(pos)
        sizes.append(half)
        centers.append(neg)
        sizes.append(half)
    return visited, pruned, worst


def estimate(owners, start_mm, end_mm, kv, *, vary_objective=False):
    """Conservative scale test allowing arbitrary signed current and ≤4 images."""
    adjustable = (OBJECTIVE, *PROJECTORS) if vary_objective else PROJECTORS
    edges = np.linspace(start_mm, end_mm, 1 + int(np.ceil((end_mm-start_mm)/3.)))
    widths = np.diff(edges)
    lo, hi = rate_enclosure(owners, edges, kv, adjustable)
    cap = 256.
    fixed = np.maximum(-lo[:, 0], hi[:, 0])
    outer = {}
    for j, key in enumerate(adjustable, 1):
        # If |I_j| is the largest current and exceeds cap, all other variable
        # terms can cancel at most |I_j| times the sum of their unit maxima.
        others = hi[:, 1:].sum(axis=1) - hi[:, j]
        lower = np.maximum(0., (lo[:, j]-others)*cap - fixed)
        outer[key] = int(_crossings(lower, widths))
    if min(outer.values()) < 5:
        raise ValueError("Outer-current dominance is inconclusive on this instrument")
    scales = np.geomspace(.0001, .30, 38)
    log_limit = 11. if vary_objective else 9.
    visited, pruned, worst = _boxes(lo, hi, widths, scales, np.diff(np.log(scales)),
                                    cap, log_limit, .5)
    if not np.isfinite(worst) or worst > 700.:
        raise ValueError("Inconclusive magnification bound")
    upper = float(np.exp(worst)*(1.+1.e-6))
    return dict(scope="Centered paraxial round windings, fixed illumination, <=4 intermediate images",
                method="Slab enclosures of the actual loop sum, Sturm comparison and logarithmic norm",
                qualification="Numerical engineering bound with guard margins, no directed rounding",
                signed_variable_currents=list(adjustable), slab_count=len(widths),
                split_current_a=cap, exterior_minimum_zeros=outer, boxes_visited=visited,
                boxes_excluded_by_zero_count=pruned, max_gain_estimate=upper,
                excludes_100000x=bool(upper < 100000.))
