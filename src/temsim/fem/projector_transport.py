"""Relativistic post-specimen transport with circular bores and physical stops.

The fixed-momentum canonical Hamiltonian in mm is -p_z/p. With F=A_phi/r
and k=eF/p for electrons, the two mechanical direction cosines are
(P_x-k*y, P_y+k*x), where P is canonical momentum divided by p.
Integrating axial flux preserves the hard-edge fringe action without
differentiating noisy axial field samples.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt

import numpy as np
from llvmlite.binding import get_host_cpu_features
from numba import njit, prange, types
from numba.extending import intrinsic
from scipy.constants import c
from scipy.interpolate import CubicSpline, CubicHermiteSpline

from temsim.fem import objective_coil
from temsim.physics.fei_tip_transport import REST_EV


@dataclass(frozen=True)
class ProjectionPaths:
    z_mm: np.ndarray
    xy_mm: np.ndarray
    final_mm: np.ndarray
    stop_index: np.ndarray
    hit: np.ndarray
    stop_z_mm: np.ndarray
    turn_checks: tuple = ()


def _flux_weights(radii_mm):
    """Common flux and on-axis derivative weights on the native radial grid."""
    s = radii_mm**2
    basis = CubicSpline(s, np.eye(len(s))).antiderivative()
    matrix = basis(s)-basis(0.)
    matrix[1:] /= 2*s[1:, None]
    matrix[0, 0] = .5
    return s, matrix.T, basis(0., 2)


def _flux_coefficients(radii_mm, bz):
    """Cubic Hermite k(s) from Bz(s) and its integral, s=r², before rigidity scaling."""
    s, matrix, derivative = _flux_weights(radii_mm)
    flux = bz @ matrix
    slope = np.empty_like(flux)
    slope[:, 1:] = (.5*bz[:, 1:] - flux[:, 1:])/s[1:]
    slope[:, 0] = .25*(bz @ derivative)
    coeff = CubicHermiteSpline(s, flux, slope, axis=1).c
    return np.ascontiguousarray(coeff.transpose(2, 1, 0))


@njit(inline="always")
def _flux(t, coeff, node, j, factor):
    a, b = coeff[node, j, 0], coeff[node, j, 1]
    d, e = coeff[node, j, 2], coeff[node, j, 3]
    return factor*(((a*t+b)*t+d)*t+e), factor*((3*a*t+2*b)*t+d)


@njit(inline="always")
def _k(x, y, coeff, dr, node, factor):
    s = x*x+y*y
    # Stay safely inside cell zero. At a radial boundary use the exact
    # original sqrt-and-divide selection including its rounding behaviour.
    j = 0 if s < .99*dr*dr else min(int(sqrt(s)/dr), coeff.shape[1]-1)
    return _flux(s-(j*dr)**2, coeff, node, j, factor)


@njit(inline="always")
def _derivative(x, y, u, v, k, dk, w2):
    inv = 1./sqrt(w2)
    radial = -2.*dk*(x*v-y*u)
    return u*inv, v*inv, (radial*x-k*v)*inv, (radial*y+k*u)*inv


@njit(inline="always")
def _velocity(p, coeff, dr, node, factor):
    x, y, px, py = p
    if not np.isfinite(x+y+px+py):
        return np.nan, np.nan, np.nan, np.nan
    k, dk = _k(x, y, coeff, dr, node, factor)
    u, v = px-k*y, py+k*x
    w2 = 1.-u*u-v*v
    if w2 <= 0 or not np.isfinite(w2):
        return np.nan, np.nan, np.nan, np.nan
    return _derivative(x, y, u, v, k, dk, w2)


@njit(inline="always")
def _rhs(p, coeff, dr, node, factor, hexes):
    if hexes is None or not len(hexes) or hexes[node, 0] == 0.:
        return _velocity(p, coeff, dr, node, factor)
    # Within each separated multipole the state uses mechanical direction
    # cosines. A_phi vanishes at both interfaces with the round-lens track.
    x, y, u, v = p
    w2 = 1.-u*u-v*v
    if not w2 > 0.:
        return np.nan, np.nan, np.nan, np.nan
    tx, ty = u/sqrt(w2), v/sqrt(w2)
    c, s, g, grad, second, third = hexes[node, 1:7]
    r2 = x*x+y*y
    if hexes.shape[1] == 11:
        # Joint field. The normal and skew components can vary independently
        # with z in the presence of clocked poles and adjacent return iron.
        b, db, d2b, d3b = hexes[node,7:11]
        w = complex(x,y)
        n = 6 if hexes[node,0] == 3. else 3
        power = w**5 if n == 6 else w*w
        h = power*w/n
        den = 4.*(n+1)
        source = complex(g,-b)
        curvature = complex(second,-d2b)
        transverse = power*(source-r2*curvature/den)
        radial = -2.*(h*curvature).imag/den
        bx,by = transverse.imag+x*radial,transverse.real+y*radial
        bz = (h*(complex(grad,-db)-r2*complex(third,-d3b)/den)).imag
        return tx, ty, factor*(by-ty*bz), factor*(tx*bz-bx)
    # Regular m=3 magnetic scalar potential through fifth degree in radius.
    # Retain the longitudinal fringe and its leading transverse correction.
    poly = (c*y*(3*x*x-y*y)-s*x*(x*x-3*y*y))/3.
    main = g-r2*second/16.
    bx = main*(2*c*x*y-s*(x*x-y*y))-x*poly*second/8.
    by = main*(c*(x*x-y*y)+2*s*x*y)-y*poly*second/8.
    bz = poly*(grad-r2*third/16.)
    return tx, ty, factor*(by-ty*bz), factor*(tx*bz-bx)


@njit(inline="always")
def _joint_hex(p, factor, hexes, node):
    """Real and imaginary parts of _rhs for n=3, preserving the complex operation order.

    In particular the zero terms in multiplication and division by a real
    number retain the signed-zero convention of the scalar implementation.
    """
    x, y, u, v = p
    w = sqrt(1.-u*u-v*v)
    tx, ty = u/w, v/w
    g, grad = hexes[node, 3], hexes[node, 4]
    second, third = hexes[node, 5], hexes[node, 6]
    b, db = -hexes[node, 7], -hexes[node, 8]
    d2b, d3b = -hexes[node, 9], -hexes[node, 10]
    r2 = x*x+y*y
    a, c = x*x-y*y, x*y+y*x
    hx, hy = a*x-c*y, a*y+c*x
    hr, hi = (hx+hy*0.)/3., (hy-hx*0.)/3.
    sx, sy = r2*second-0.*d2b, r2*d2b+0.*second
    dx, dy = r2*third-0.*d3b, r2*d3b+0.*third
    qx, qy = g-(sx+sy*0.)/16., b-(sy-sx*0.)/16.
    radial = -2.*(hr*d2b+hi*second)/16.
    bx, by = (a*qy+c*qx)+x*radial, (a*qx-c*qy)+y*radial
    bz = hr*(db-(dy-dx*0.)/16.)+hi*(grad-(dx+dy*0.)/16.)
    return tx, ty, factor*(by-ty*bz), factor*(tx*bz-bx)


@njit(inline="always")
def _advance(p, k, h):
    return p[0]+k[0]*h, p[1]+k[1]*h, p[2]+k[2]*h, p[3]+k[3]*h


@njit(inline="always")
def _multipole_map(p, rigidity_inverse, excitation):
    """Equivalent rotational term of a compensated multipole system.

    The generating potential is -sum(K_n r^(n+1)/(n+1)). This changes
    canonical momentum only, preserving angular momentum and phase space.
    Assume the second-order interaction scales as inverse rigidity squared.
    """
    x, y, px, py = p
    reference, k3, k5, k7 = excitation
    s = x*x+y*y
    gradient = s*(k3+s*(k5+s*k7))*(rigidity_inverse/reference)**2
    return x, y, px+gradient*x, py+gradient*y


@njit(inline="always")
def _first_cell(p, coeff, node, factor):
    x, y, px, py = p
    s = x*x+y*y
    # Cell zero uses exactly the full Hermite polynomial, including dk.
    k, dk = _flux(s, coeff, node, 0, factor)
    u, v = px-k*y, py+k*x
    w2 = 1.-u*u-v*v
    return _derivative(x, y, u, v, k, dk, w2), s


@intrinsic
def _prefer_wide_vectors(typingctx):
    """Ask LLVM for eight double lanes on AVX-512 hosts, locally to this loop.

    The hint leaves vectorization legality and instruction selection to LLVM.
    No fast math, target feature overrides or process-wide flags are applied.
    """
    def codegen(context, builder, signature, args):
        if get_host_cpu_features().get("avx512f", False):
            builder.function.attributes.update({'"prefer-vector-width"="512"'})
        return context.get_dummy_value()

    return types.void(), codegen


@njit(error_model="numpy")
def _try_first_cell(state, target, coeff, j, h, factors, limit, radius2):
    """Vectorize independent rays with a common interpolation cell.

    A trial touches only scratch space. An invalid stage or stop retries
    the entire step with full cell selection and individual loss handling.
    IEEE infinities/NaNs in the speculative evaluation force that retry.
    """
    _prefer_wide_vectors()
    invalid = 0
    for i in range(len(factors)):
        p = state[0, i], state[1, i], state[2, i], state[3, i]
        factor = factors[i]
        a, r1 = _first_cell(p, coeff, 2*j, factor)
        b, r2 = _first_cell(_advance(p, a, h*.5), coeff, 2*j+1, factor)
        d, r3 = _first_cell(_advance(p, b, h*.5), coeff, 2*j+1, factor)
        e, r4 = _first_cell(_advance(p, d, h), coeff, 2*j+2, factor)
        nxt = _advance(_advance(_advance(_advance(p, a, h/6.), b, h/3.), d, h/3.), e, h/6.)
        good = (r1 < limit) & (r2 < limit) & (r3 < limit) & (r4 < limit)
        good &= (r1 < radius2) & (nxt[0]**2+nxt[1]**2 < radius2)
        good &= np.isfinite(nxt[0]+nxt[1]+nxt[2]+nxt[3])
        invalid += int(not good)
        target[0, i], target[1, i] = nxt[0], nxt[1]
        target[2, i], target[3, i] = nxt[2], nxt[3]
    return invalid == 0


@njit(error_model="numpy")
def _try_hex(state, target, hexes, j, h, factors, radius2):
    _prefer_wide_vectors()
    invalid = 0
    for i in range(len(factors)):
        p = state[0, i], state[1, i], state[2, i], state[3, i]
        factor = factors[i]
        a = _joint_hex(p, factor, hexes, 2*j)
        b = _joint_hex(_advance(p, a, h*.5), factor, hexes, 2*j+1)
        d = _joint_hex(_advance(p, b, h*.5), factor, hexes, 2*j+1)
        e = _joint_hex(_advance(p, d, h), factor, hexes, 2*j+2)
        nxt = _advance(_advance(_advance(_advance(p, a, h/6.), b, h/3.), d, h/3.), e, h/6.)
        good = (p[0]*p[0]+p[1]*p[1] < radius2) & (nxt[0]**2+nxt[1]**2 < radius2)
        good &= np.isfinite(nxt[0]+nxt[1]+nxt[2]+nxt[3])
        invalid += int(not good)
        target[0, i], target[1, i] = nxt[0], nxt[1]
        target[2, i], target[3, i] = nxt[2], nxt[3]
    return invalid == 0


@njit
def _unpowered_steps(hexes, count):
    """A de-energised multipole still has its own mechanical momentum convention."""
    dark = np.zeros(count, np.bool_)
    if len(hexes) and hexes.shape[1] == 11:
        for j in range(count):
            if hexes[2*j, 0] == 0.:
                continue
            ok = True
            for k in range(2*j, 2*j+3):
                ok &= hexes[k, 0] != 0.
                for t in range(3, 11):
                    ok &= hexes[k, t] == 0.
            dark[j] = ok
    return dark


@njit(error_model="numpy")
def _try_unpowered(state, target, n, h, radius2):
    """Retain all four RK4 position additions, with zero magnetic force.

    All three joint-field nodes must be exactly zero. Use division here,
    unlike the round-field reciprocal multiply. Signed-zero momenta and
    invalid or nearly turning states fall back to the scalar equations.
    """
    _prefer_wide_vectors()
    invalid = 0
    for i in range(n):
        x, y, u, v = state[0, i], state[1, i], state[2, i], state[3, i]
        w2 = 1.-u*u-v*v
        w = sqrt(w2)
        tx, ty = u/w, v/w
        a, b = tx*(h/6.), ty*(h/6.)
        c, d = tx*(h/3.), ty*(h/3.)
        ex, ey = (((x+a)+c)+c)+a, (((y+b)+d)+d)+b
        good = (w2 > 1.e-16) & (u != 0.) & (v != 0.)
        good &= (x*x+y*y < radius2) & (ex*ex+ey*ey < radius2)
        invalid += int(not good)
        target[0, i], target[1, i] = ex, ey
        target[2, i], target[3, i] = u, v
    return invalid == 0


def _trace(initial, factor, canonical, z, coeff, dr, radii, owners, obs, keep, checkpoint=None,
           cs_index=-1, excitation=(1., 0., 0., 0.), hexes=None):
    """Share compiled code between display, full census and checkpoint segments."""
    if checkpoint is None:
        checkpoint = np.empty((0, 4))
    if hexes is None:
        hexes = np.empty((0, 11))
    return _trace_batch(initial, factor, canonical, z, coeff, dr, radii, owners, obs, keep,
                        checkpoint, cs_index, excitation, hexes)


@njit(parallel=True, nogil=True, cache=True)
def _trace_batch(initial, factor, canonical, z, coeff, dr, radii, owners, obs, keep,
                 checkpoint, cs_index, excitation, hexes):
    paths = np.full((keep, len(obs), 2), np.nan)
    final = np.full((len(initial), 2), np.nan)
    loss = np.full(len(initial), -1, dtype=np.int32)
    end_z = np.full(len(initial), z[-1])
    # Advance a small group together so each field row stays hot in cache.
    # The outer index and returned arrays retain the original electron order.
    unpowered = _unpowered_steps(hexes, len(z)-1)
    # Eight-ray groups can miss LLVM's vector loop entirely. Give the
    # 64 displayed rays four packets. Full censuses amortize each field
    # lookup and runtime alias check across up to 128 independent rays.
    block = min(128, max(1, len(initial)//8))
    if 8 <= block < 16:
        block = 16
    for ib in prange((len(initial)+block-1)//block):
        start = np.int64(ib)*block
        end = min(start+block, len(initial))
        alive = end-start
        state = np.empty((4, block))
        target = np.empty((4, block))
        factors = factor[start:end]
        for i in range(start, end):
            x, y, u, v = initial[i]
            if not canonical:
                k, _ = _k(x, y, coeff, dr, 0, factor[i])
                norm = sqrt(1.+u*u+v*v)
                u, v = u/norm+k*y, v/norm-k*x
            state[0, i-start], state[1, i-start] = x, y
            state[2, i-start], state[3, i-start] = u, v
            if i < keep:
                paths[i, 0, 0], paths[i, 0, 1] = x, y
        oi = 1
        retry_at = 0
        for j in range(len(z)-1):
            h = z[j+1]-z[j]
            record = oi < len(obs) and j+1 == obs[oi]
            # A short preview packet can also take the field-free drift.
            # This avoids four complex multipole evaluations per ray even
            # when there are too few lanes for the other vector kernels.
            if (j >= retry_at and alive == end-start and j != cs_index
                    and (block >= 8 or (len(initial) >= 8 and unpowered[j]))):
                ok = False
                if (not len(hexes) or
                        (hexes[2*j, 0] == 0. and hexes[2*j+1, 0] == 0. and hexes[2*j+2, 0] == 0.)):
                    ok = _try_first_cell(state, target, coeff, j, h, factors, .99*dr*dr, radii[j]**2)
                elif unpowered[j] and abs(radii[j]) < 1.e6 and abs(h) < 1.e6:
                    # Stay within a conservative finite domain for the scalar
                    # fifth powers, even at the minimum accepted forward speed.
                    ok = _try_unpowered(state, target, len(factors), h, radii[j]**2)
                elif (hexes.shape[1] == 11 and hexes[2*j, 0] != 0. and hexes[2*j, 0] != 3.
                      and hexes[2*j, 0] == hexes[2*j+1, 0] == hexes[2*j+2, 0]):
                    ok = _try_hex(state, target, hexes, j, h, factors, radii[j]**2)
                if ok:
                    state, target = target, state
                    if record:
                        for i in range(start, min(end, keep)):
                            paths[i, oi, 0], paths[i, oi, 1] = state[0, i-start], state[1, i-start]
                        oi += 1
                    continue
                # A broad beam is likely to span multiple cells at the next
                # few nodes too. This delays only the speculative fast path.
                retry_at = j+32
            for i in range(start, end):
                if loss[i] != -1:
                    continue
                t = i-start
                p = state[0, t], state[1, t], state[2, t], state[3, t]
                if p[0]*p[0]+p[1]*p[1] >= radii[j]**2:
                    loss[i], end_z[i] = owners[j], z[j]
                    alive -= 1
                    continue
                if j == cs_index:
                    p = _multipole_map(p, factor[i], excitation)
                a = _rhs(p, coeff, dr, 2*j, factor[i], hexes)
                b = _rhs(_advance(p, a, h*.5), coeff, dr, 2*j+1, factor[i], hexes)
                d = _rhs(_advance(p, b, h*.5), coeff, dr, 2*j+1, factor[i], hexes)
                e = _rhs(_advance(p, d, h), coeff, dr, 2*j+2, factor[i], hexes)
                nxt = _advance(_advance(_advance(_advance(p, a, h/6.), b, h/3.), d, h/3.), e, h/6.)
                if not np.isfinite(nxt[0]+nxt[1]+nxt[2]+nxt[3]):
                    loss[i], end_z[i] = -2, z[j]
                    alive -= 1
                    continue
                if nxt[0]**2+nxt[1]**2 >= radii[j]**2:
                    loss[i], end_z[i] = owners[j], z[j+1]
                    alive -= 1
                    continue
                state[0, t], state[1, t] = nxt[0], nxt[1]
                state[2, t], state[3, t] = nxt[2], nxt[3]
                if record and i < keep:
                    paths[i, oi, 0], paths[i, oi, 1] = nxt[0], nxt[1]
            if not alive:
                break
            if record:
                oi += 1
        for i in range(start, end):
            if loss[i] == -1:
                final[i, 0], final[i, 1] = state[0, i-start], state[1, i-start]
                if len(checkpoint):
                    for q in range(4):
                        checkpoint[i, q] = state[q, i-start]
    return paths, final, loss, end_z


class ProjectorTransport:
    """Prepare one fixed-current instrument. Each ray retains its own energy."""

    def __init__(self, field, geometry, currents_a, *, subdivide=1, corrector=None, ol_substeps=8,
                 verification_fields=None, live_grid=False):
        self.geometry = geometry
        amps = np.array([currents_a[k] for k in field.names])
        r, knots = field.radii_mm, field.z_mm
        h = np.diff(knots)
        if (not np.isfinite(amps).all() or not np.allclose(h, h[0]) or
                not np.allclose(np.diff(r), r[1]) or r[0] != 0 or
                not np.allclose(knots[[0,-1]], [geometry.sample_z_mm, geometry.detector_z_mm], rtol=0, atol=1.e-8)):
            raise ValueError("Invalid field, projection grid or detector reference")
        # In field-free drifts transport is exactly linear. Keep <=1 mm for
        # display. Retain the full FEM grid and adjacent samples at every edge.
        fixed = hasattr(field, "bz_t")
        if fixed:
            field.require_currents(amps)
        active = np.any(field.bz_t_r != 0.,axis=1) if fixed else np.any(field.bz_t_per_a != 0., axis=1)
        dense = np.convolve(active.astype(int), np.ones(min(9, len(knots))), "same") > 0
        dense[::max(1, round(1./h[0]))] = True
        physical = field.meta.get("image_insert")
        if physical:
            if corrector is not None:
                raise ValueError("The distributed transfer excludes an equivalent Cs map")
            for key in physical["rotation_rad"]:
                dense |= abs(knots-physical["z_mm"][key]) < 20.5
        faces = geometry.boundaries_mm
        selected = knots[dense]
        selected = selected[np.all(abs(selected[:, None]-faces)>1.e-9, axis=1)]
        z = np.unique(np.r_[faces, selected])
        if fixed:
            from temsim.fem.projector_calibration import resolve_window_edges
            z = resolve_window_edges(z, field)
        if subdivide not in (1, 2, 4):
            raise ValueError("Use 1, 2 or 4 integration steps per field interval")
        if subdivide > 1:
            split = (np.diff(z) <= 1.01*h[0])
            extra = z[:-1][split, None] + np.diff(z)[split, None]*np.arange(1,subdivide)/subdivide
            z = np.unique(np.r_[z, extra.ravel()])
        spec = field.meta.get("objective_field")
        if isinstance(spec, dict) and spec.get("schema") == objective_coil.SCHEMA:
            if fixed or amps[0] != spec["main_A"]:
                raise ValueError("The auxiliary objective needs its frozen linear series current")
            # The much stronger asymmetric post-field needs smaller RK steps
            # only inside its own support. Preserve all physical stop faces.
            factor = field.meta["ol_post_substeps"] // subdivide
            local = z[:-1] < field.meta["windows_mm"]["OL"][1]
            extra = z[:-1][local, None] + np.diff(z)[local, None]*np.arange(1, factor)/factor
            z = np.unique(np.r_[z, extra.ravel()])
        self.cs_index = -1
        self.excitation = (1., 0., 0., 0.)
        if physical or corrector is not None:
            if ol_substeps not in (1, 2, 4, 8, 16) or ol_substeps < subdivide:
                raise ValueError("Invalid corrected objective integration refinement")
            local = z[:-1] < field.meta["windows_mm"]["OL"][1]+4*h[0]
            ratio = ol_substeps//subdivide
            extra = z[:-1][local, None] + np.diff(z)[local, None]*np.arange(1, ratio)/ratio
            z = np.unique(np.r_[z,extra.ravel()])
        if physical:
            for key in physical["rotation_rad"]:
                if np.any(active[abs(knots-physical["z_mm"][key]) < 20.+2*h[0]]):
                    raise ValueError("The mechanical hexapole interval must be free of round-lens flux")
            for centre in physical["z_mm"].values():
                z = np.unique(np.r_[z[abs(z-centre)>1.e-8],centre])
        if corrector is not None:
            position = float(corrector["z_mm"])
            if (fixed or not field.meta["windows_mm"]["OL"][1] < position < field.meta["windows_mm"]["DL"][0]
                    or np.any(active[np.abs(knots-position) < 4*h[0]])):
                raise ValueError("Place the multipole equivalent in the field-free OL to DL drift")
            z = np.unique(np.r_[z[abs(z-position)>1.e-10], position])
            self.cs_index = int(np.searchsorted(z, position))
            self.set_corrector(corrector["energy_ev"], corrector["strengths"])
        self.z = z
        self.radii = limits = geometry.radii_mm(z)
        adapter = any(s[3] == "camera_adapter" for s in geometry.stops)
        if np.max(limits) > r[-1]+1.e-9 and not adapter:
            raise ValueError("Bore exceeds the computed radial field")
        self.owners = owners = np.full(len(limits), -1, dtype=np.int32)
        mid = (z[:-1]+z[1:])*.5
        for i,(lo, hi, radius, _) in enumerate(geometry.stops):
            owners[(mid >= lo) & (mid <= hi) & (limits == radius)] = i
        if (owners < 0).any():
            raise ValueError("Unidentified physical projector stop")
        self.obs = np.unique(np.searchsorted(z, np.r_[faces, np.arange(z[0], z[-1], .5)]))
        if self.cs_index >= 0:
            self.obs = np.union1d(self.obs, [self.cs_index])
        if physical:
            self.obs = np.union1d(self.obs, np.searchsorted(z, list(physical["z_mm"].values())))
        nodes = np.sort(np.r_[z, mid])
        bz = field.bz_t_r if fixed else field.bz_t_per_a_r @ amps
        axis = field.bz_t if fixed else field.bz_t_per_a @ amps
        if not np.allclose(bz[:, 0], axis, atol=1.e-10, rtol=1.e-10):
            raise ValueError("Radial field differs from projector calibration on axis")
        spline = CubicSpline(knots, bz)
        if live_grid:
            # The live relay checks the axial reconstruction against these
            # same samples. Avoid fitting a second 41-column spline.
            from .live_relay import initial_flux
            values = spline(nodes)
            self.coeff, fast = initial_flux(r, values)
            self._live_grid = nodes, spline, values, fast
        else:
            self.coeff = _flux_coefficients(r, spline(nodes))
        self.field_samples = knots, r, bz
        self.dr = float(r[1])
        self.sample_bz_t = float(bz[0, 0])
        self.hexes = None
        if verification_fields is not None:
            from .image_bore import multipoles
            if not physical or not physical.get("joint_sha256"):
                raise ValueError("Mesh verification requires a joint 3D insert")
            self.hexes = multipoles(nodes, physical, verification_fields)
        elif physical:
            from .image_column import hex_samples
            self.hexes = hex_samples(nodes, physical)
        if adapter:
            from .camera_adapter import check_adapter_drift
            check_adapter_drift(geometry, field, spline, nodes, self.hexes, self.cs_index)

    def set_corrector(self, energy_ev, strengths):
        """Set fixed equivalent strengths in mm^-3, mm^-5 and mm^-7 at design energy."""
        if (self.cs_index < 0 or np.shape(strengths) != (3,)
                or not np.isfinite([energy_ev, *strengths]).all() or energy_ev <= 0):
            raise ValueError("Invalid multipole corrector setting or missing corrector plane")
        reference = c*.001/np.sqrt(energy_ev*(energy_ev+2.*REST_EV))
        self.excitation = (float(reference), *map(float, strengths))

    def trace(self, states, energy_ev, *, canonical=False, keep=64, check_turns=False):
        """Input [x_mm,y_mm,tx,ty]. tx,ty are slopes or normalised canonical momenta."""
        initial = np.ascontiguousarray(states, dtype=float)
        energy = np.broadcast_to(np.asarray(energy_ev, float), len(initial))
        if (initial.shape != (len(initial), 4) or not np.isfinite(initial).all()
                or not np.isfinite(energy).all() or np.any(energy <= 0) or keep < 0
                or np.any(np.hypot(initial[:, 0], initial[:, 1]) > self.radii[0])):
            raise ValueError("Invalid specimen exit states")
        factor = c*.001/np.sqrt(energy*(energy+2.*REST_EV))
        paths, final, loss, end_z = _trace(initial, factor, canonical, self.z, self.coeff, self.dr,
                                            self.radii, self.owners, self.obs, min(keep, len(initial)),
                                            None, self.cs_index, self.excitation, self.hexes)
        checks = ()
        if check_turns and np.any(loss == -2):
            from temsim.fem.projector_turns import check_forward_limit
            checks = tuple(check_forward_limit(self, initial, factor, canonical, i, paths, loss, end_z)
                           for i in np.flatnonzero(loss == -2))
        if np.any(loss == -2):
            raise ValueError("An outgoing electron lost forward momentum or left the field domain")
        hit = (loss == -1) & self.geometry.active(final[:, 0], final[:, 1])
        return ProjectionPaths(self.z[self.obs], paths, final, loss, hit, end_z, checks)
