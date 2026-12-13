"""Time-domain, three-momentum transport to the first annular metal surface."""

import math

import numpy as np
from numba import njit, prange
from scipy.constants import c, e, m_e

from temsim.physics.discrete_gradient import discrete_gradient_update

REST_EV = m_e * c * c / e


@njit(cache=True)
def field_at(x, y, z, field):
    (
        raxis,
        zaxis,
        voltage,
        cut,
        lookup,
        origin,
        inverse,
        gradient,
        phi0,
        core,
        core_slope,
    ) = field
    s = x * x + y * y
    i = np.searchsorted(raxis, np.sqrt(s), side="right") - 1
    j = np.searchsorted(zaxis, z, side="right") - 1
    if i < 0 or j < 0 or i + 1 >= len(raxis) or j + 1 >= len(zaxis):
        raise ValueError("Particle outside solved electric field")
    ds = raxis[i + 1] ** 2 - raxis[i] ** 2
    dz = zaxis[j + 1] - zaxis[j]
    u, v = (s - raxis[i] ** 2) / ds, (z - zaxis[j]) / dz
    if cut[i, j] >= 0:
        parent = 2 * cut[i, j] + int(v > u)
        for slot in range(2):
            it = lookup[parent, slot]
            if it < 0:
                continue
            a, b = s - origin[it, 0], z - origin[it, 1]
            h = inverse[it, 0, 0] * a + inverse[it, 0, 1] * b
            k = inverse[it, 1, 0] * a + inverse[it, 1, 1] * b
            if min(h, k) >= -1e-9 and h + k <= 1 + 1e-9:
                gs, gz = gradient[it]
                return phi0[it] + gs * a + gz * b, -2 * x * gs, -2 * y * gs, -gz
        return 0.0, 0.0, 0.0, 0.0
    a, b, v0, v1 = (
        voltage[i, j],
        voltage[i + 1, j],
        voltage[i, j + 1],
        voltage[i + 1, j + 1],
    )
    lo, hi = (1 - u) * a + u * b, (1 - u) * v0 + u * v1
    gs0, gs1 = (b - a) / ds, (v1 - v0) / ds
    if s < core[j]:
        gs0 = core_slope[j]
        lo = voltage[0, j] + s * gs0
    if s < core[j + 1]:
        gs1 = core_slope[j + 1]
        hi = voltage[0, j + 1] + s * gs1
    gs = (1 - v) * gs0 + v * gs1
    return (1 - v) * lo + v * hi, -2 * x * gs, -2 * y * gs, -(hi - lo) / dz


@njit(cache=True)
def bfield(x, y, z, b):
    """Evaluate a prepared gun table at SI coordinates, using its physical radial cells."""
    if isinstance(b, tuple):
        return _gun_field(x, y, z, b[0], b[1])
    return _gun_field(x, y, z, b, None)


@njit(cache=True)
def _gun_field(x, y, z, b, radii):
    # The fit has support on the full +/-8 mm square. Steps inside the metal
    # are stopped on its first surface before it can contribute a trajectory.
    last_z = (b.shape[0] - 1) * 0.0005 - 0.002 if b.shape[3] == 3 else 0.452
    if max(abs(x), abs(y)) > 0.008 or z < -0.002 or z > last_z:
        raise ValueError("Particle outside recomputed volume-field table")
    if b.shape[3] == 3:
        # Unaveraged Cartesian B components sampled on a cylindrical FEM bore.
        rz = (z + 0.002) / 0.0005
        radius = math.hypot(x, y)
        if radii is None:
            rr = radius * (b.shape[1] - 1) / 0.012
            ir = min(b.shape[1] - 2, int(rr))
            tr = rr - ir
        else:
            ir = min(len(radii) - 2, np.searchsorted(radii, radius, side="right") - 1)
            tr = (radius - radii[ir]) / (radii[ir + 1] - radii[ir])
        ra = (math.atan2(y,x) % (2*math.pi))*b.shape[2]/(2*math.pi)
        iz=min(b.shape[0]-2,int(rz))
        ia=int(ra)
        tz,ta=rz-iz,ra-ia
        out=np.zeros(3)
        for k in range(2):
            for l in range(2):
                for m in range(2):
                    w=(tz if k else 1-tz)*(tr if l else 1-tr)*(ta if m else 1-ta)
                    for component in range(3):
                        out[component]+=w*b[iz+k,ir+l,(ia+m)%b.shape[2],component]
        return out[0],out[1],out[2]
    z0 = -0.002
    dz = 0.002
    j = min(int((z - z0) / dz), len(b) - 1)
    t = z - (z0 + j * dz)
    x = x / 0.008
    y = y / 0.008
    xp = (1.0, x, x * x, x**3, x**4)
    yp = (1.0, y, y * y, y**3, y**4)
    out = np.zeros(3)
    k = 0
    for degree in range(5):
        for a in range(degree + 1):
            f = xp[a] * yp[degree - a]
            for w in range(3):
                p = b[j, k, w]
                out[w] += f * (((p[0] * t + p[1]) * t + p[2]) * t + p[3])
            k += 1
    return out[0], out[1], out[2]


@njit(cache=True)
def first_hit(x, y, z, dx, dy, dz, parts):
    first = 2.0
    owner = -1
    for i in range(len(parts)):
        za, zb, inner, outer = parts[i]
        if max(z, z + dz) < za or min(z, z + dz) > zb:
            continue
        lo, hi = 0.0, 1.0
        if dz != 0.0:
            a, b = (za - z) / dz, (zb - z) / dz
            lo, hi = max(0.0, min(a, b)), min(1.0, max(a, b))
        if lo > hi or lo >= first:
            continue
        xx, yy = x + lo * dx, y + lo * dy
        r2 = xx * xx + yy * yy
        if inner * inner <= r2 <= outer * outer:
            candidate = lo
        else:
            qa = dx * dx + dy * dy
            qb = xx * dx + yy * dy
            if qa == 0.0:
                continue
            outside = r2 > outer * outer
            qc = r2 - (outer * outer if outside else inner * inner)
            disc = qb * qb - qa * qc
            if disc < 0.0 or (outside and qb >= 0.0):
                continue
            root = math.sqrt(disc)
            if outside:
                t = qc / (-qb + root)
            elif qb >= 0.0:
                t = -qc / (qb + root)
            else:
                t = (-qb + root) / qa
            candidate = lo + t
        if lo <= candidate <= hi and candidate < first:
            first, owner = candidate, i
    return first, owner


@njit(cache=True)
def sag(x, y):
    radius = 1e-7
    r = np.hypot(x, y)
    half = 5 * np.pi / 180
    if r < radius * np.cos(half):
        return -r * r / (radius + np.sqrt(max(0.0, radius**2 - r * r)))
    return -radius * (1 - np.sin(half)) - (r - radius * np.cos(half)) / np.tan(half)


@njit(cache=True)
def momentum_energy(ux, uy, uz):
    u2 = ux * ux + uy * uy + uz * uz
    return REST_EV * u2 / (1 + np.sqrt(1 + u2))


@njit(cache=True)
def _triangle_fraction(h, k, dh, dk, lo, hi):
    """Clip the parameter interval of a straight (r²,z) segment to one P1 cell."""
    for value, increment in ((h, dh), (k, dk), (1.-h-k, -dh-dk)):
        if increment > 0.:
            lo = max(lo, -value/increment)
        elif increment < 0.:
            hi = min(hi, -value/increment)
        elif value < 0.:
            return 0.
    return max(0., hi-lo)


@njit(cache=True)
def _cap_gradient(s, z, ds, dz, field):
    """Line average of (dPhi/ds,dPhi/dz) along a step in s=r² and z.

    Each piece of a cut cell has constant gradient. On a regular cell
    the interpolated potential is bilinear, hence the midpoint gradient
    is exact on each clipped interval. The unmeshed metal is at zero.
    """
    r, za, voltage, cut, lookup, origin, inverse, gradient, _, core, slope = field
    i = np.searchsorted(r, math.sqrt(s), side="right")-1
    j = np.searchsorted(za, z, side="right")-1
    start, gs, gz = 0., 0., 0.
    while start < 1.:
        if i < 0 or j < 0 or i+1 >= len(r) or j+1 >= len(za):
            raise ValueError("Cap segment outside electric FEM mesh")
        a, b = r[i]*r[i], r[i+1]*r[i+1]
        u, v = za[j], za[j+1]
        radial = ((b if ds > 0. else a)-s)/ds if ds != 0. else 2.
        axial = ((v if dz > 0. else u)-z)/dz if dz != 0. else 2.
        stop = min(1., radial, axial)
        if stop > start:
            cell = cut[i, j]
            if cell >= 0:
                # Up to two vacuum triangles per parent, with the original
                # electrode retained. No continuation of the field into metal.
                for parent in range(2*cell, 2*cell+2):
                    for slot in range(2):
                        ix = lookup[parent, slot]
                        if ix < 0:
                            continue
                        p, q = s-origin[ix, 0], z-origin[ix, 1]
                        mat = inverse[ix]
                        h = mat[0, 0]*p+mat[0, 1]*q
                        k = mat[1, 0]*p+mat[1, 1]*q
                        dh = mat[0, 0]*ds+mat[0, 1]*dz
                        dk = mat[1, 0]*ds+mat[1, 1]*dz
                        weight = _triangle_fraction(h, k, dh, dk, start, stop)
                        gs += weight*gradient[ix, 0]
                        gz += weight*gradient[ix, 1]
            else:
                mid = .5*(start+stop)
                sm, zm = s+mid*ds, z+mid*dz
                t = (zm-u)/(v-u)
                left, right = voltage[i,j], voltage[i,j+1]
                g0 = (voltage[i+1,j]-left)/(b-a)
                g1 = (voltage[i+1,j+1]-right)/(b-a)
                lo, hi = left+(sm-a)*g0, right+(sm-a)*g1
                if sm < core[j]:
                    g0 = slope[j]
                    lo = voltage[0,j]+sm*g0
                if sm < core[j+1]:
                    g1 = slope[j+1]
                    hi = voltage[0,j+1]+sm*g1
                gs += (stop-start)*((1.-t)*g0+t*g1)
                gz += (stop-start)*(hi-lo)/(v-u)
            start = stop
        if radial <= stop:
            i += 1 if ds > 0. else -1
        if axial <= stop:
            j += 1 if dz > 0. else -1
    return gs, gz


@njit(cache=True)
def advance(x, y, z, ux, uy, uz, dt, phi, e0, ef, bf, resolve_cap=True):
    g0 = math.sqrt(1 + ux * ux + uy * uy + uz * uz)
    a, b, d = (
        ux - e * dt / (m_e * c) * e0[0],
        uy - e * dt / (m_e * c) * e0[1],
        uz - e * dt / (m_e * c) * e0[2],
    )
    for _ in range(32):
        total = g0 + math.sqrt(1 + a * a + b * b + d * d)
        move = c * dt / total
        dx, dy, dz = move * (ux + a), move * (uy + b), move * (uz + d)
        mx, my, mz = x + 0.5 * dx, y + 0.5 * dy, z + 0.5 * dz
        if resolve_cap and abs(z) <= 1.e-7:
            # The cap is 100 nm in radius. At its cut cells a single
            # midpoint can mistake an axial field jump for a radial kick.
            # Delta s = 2 r_mid . Delta r, so this gradient preserves
            # electric work and gives zero electric torque about z.
            gs, gz = _cap_gradient(x*x+y*y, z, 2.*(mx*dx+my*dy), dz, ef)
            ex, ey, ez = -2.*mx*gs, -2.*my*gs, -gz
        else:
            _, ex, ey, ez = field_at(mx, my, mz, ef)
        bx, by, bz = bfield(mx, my, mz, bf)
        phi1, ex1, ey1, _ = field_at(x + dx, y + dy, z + dz, ef)
        # A step across the end of a purely axial accelerating field samples
        # only one side at its midpoint. Resolve the remaining electric work
        # along z alone, otherwise the work correction injects transverse
        # momentum. Keep the physical displacement and magnetic push intact.
        if (abs(dz) > max(abs(dx), abs(dy))
                and e0[0] == e0[1] == ex == ey == ex1 == ey1 == 0.0):
            work_dx, work_dy = 0.0, 0.0
        else:
            # field_at is axisymmetric: phi = phi(x*x+y*y, z). Project
            # only the work correction onto the midpoint meridional plane.
            # For this orthogonal projection P, (P dr).dr = |P dr|^2 and
            # E.(P dr) = E.dr. Thus electric work is unchanged and its
            # correction cannot exert an artificial torque about z.
            mr2 = mx*mx + my*my
            factor = (mx*dx + my*dy)/mr2 if mr2 > 0.0 else 0.0
            work_dx, work_dy = factor*mx, factor*my
        na, nb, nd = discrete_gradient_update(
            ux, uy, uz, total, work_dx, work_dy, dz, ex, ey, ez, bx, by, bz, phi, phi1, dt
        )
        err = (na - a) ** 2 + (nb - b) ** 2 + (nd - d) ** 2
        if err <= (5e-11) ** 2 * max(
            1e-18, ux * ux + uy * uy + uz * uz, na * na + nb * nb + nd * nd
        ):
            return True, dx, dy, dz, na, nb, nd, phi1
        a, b, d = na, nb, nd
    return False, 0.0, 0.0, 0.0, ux, uy, uz, phi


@njit(cache=True)
def _gun_station(row, x, y, z, ux, uy, uz, clock, ef, bf):
    """Record an accepted state and the fields at it, in SI with u=p/(m_e c).

    E is the local field at the node. The pusher averages the potential
    gradient across cut cells near the tip before enforcing the electric work.
    """
    potential, ex, ey, ez = field_at(x, y, z, ef)
    bx, by, bz = bfield(x, y, z, bf)
    row[0], row[1], row[2] = x, y, z
    row[3], row[4], row[5] = ux, uy, uz
    row[6], row[7], row[8] = ex, ey, ez
    row[9], row[10], row[11] = bx, by, bz
    row[12], row[13] = potential, clock


@njit(cache=True, parallel=True, nogil=True)
def transport(phase, ef, bf, parts, z_plot, n_plot, step_scale, energy_audit=None, gun_exit_m=0.45,
              step_positions=None, station_z_m=None, station_states=None,
              resolve_cap=True, cap_refinement=1):
    """Optionally record kinetic and potential-balance minima through each first contact.

    Audit columns are min kinetic eV, min potential-balance eV at accepted
    positions, min longitudinal u, accepted segments and nonfinite samples.
    The kinetic minimum includes the interior of the interpolated momentum
    segment, including steps truncated by a material surface.

    Optional station rows contain the actual emission point, the first
    accepted step ending at or beyond each interior target, and the exit
    state for survivors. Sampling does not split or advance a step. Material
    contacts belong to the endpoint table, not the in-vacuum station rows.

    Near the 100 nm tip the default integrates the FEM gradient piece by
    piece. Keep coarse traces at least as fine as a 1/8 gun grid there.
    The midpoint control and extra near-surface refinement are for A/B
    diagnostics. Neither alters the field, emitting surface or aperture.
    """
    if cap_refinement < 1:
        raise ValueError("Expected a positive cap refinement")
    n = len(phase)
    if step_positions is not None and (n != 1 or step_positions.shape != (100001, 3)):
        raise ValueError("Single-electron step history requires room for the initial position and all accepted steps")
    if energy_audit is not None and energy_audit.shape != (n, 5):
        raise ValueError("Expected one five-column energy audit row per primary")
    if (station_z_m is None) != (station_states is None):
        raise ValueError("Gun stations require both target positions and a state buffer")
    if station_z_m is not None and station_states is not None:
        if (len(station_z_m) < 2 or station_z_m[0] != 0. or station_z_m[-1] != gun_exit_m
                or station_states.shape != (n, len(station_z_m), 14)):
            raise ValueError("Expected launch to gun-exit stations and 14 values per state")
        for j in range(1, len(station_z_m)):
            if not station_z_m[j] > station_z_m[j-1]:
                raise ValueError("Gun station targets must increase")
    state = np.zeros((n, 10))
    event = np.full(n, -9, np.int32)
    paths = np.full((n_plot, len(z_plot), 2), np.nan, np.float32)
    # A gun run at 1/32 of the native step (scale 0.5) needs about
    # 194k segments to reach 450 mm. Keep the 100k limit for the fixed
    # single-ray history buffer and all ordinary grids. Exhaustion still
    # returns -9, never an aperture hit.
    step_limit = 200000 if step_positions is None and 0.0 < step_scale < 0.03125 else 100000
    for k in prange(n):
        x, y, z, ux, uy, uz = phase[k]
        if step_positions is not None:
            step_positions[0] = (x, y, z)
        phi = field_at(x, y, z, ef)[0]
        ref = momentum_energy(ux, uy, uz) - phi
        if energy_audit is not None:
            minimum_k = momentum_energy(ux, uy, uz)
            minimum_balance = minimum_k
            minimum_uz = uz
            audited_steps = 0
            invalid = int(not np.isfinite(minimum_k + phi))
        clock = 0.0
        peak_error = 0.0
        slowest = 1e9
        max_radius = 0.0
        obs = 0
        station = 1
        if station_states is not None:
            station_states[k, :, :] = np.nan
            _gun_station(station_states[k, 0], x, y, z, ux, uy, uz, clock, ef, bf)
        for it in range(step_limit):
            _, ex, ey, ez = field_at(x, y, z, ef)
            g = math.sqrt(1 + ux * ux + uy * uy + uz * uz)
            speed = c * math.sqrt(ux * ux + uy * uy + uz * uz) / g
            acc = e / m_e * math.sqrt(ex * ex + ey * ey + ez * ez)
            scale = min(step_scale, .0625) if resolve_cap and abs(z) <= 1.e-7 else step_scale
            ds = scale * min(
                9e-6 if z < 0.002 else 5e-5 if z < 0.040 else 0.00022,
                0.045 * (1e-7 + math.sqrt(x * x + y * y + z * z)),
            )
            if z < 2.e-9:
                ds /= cap_refinement
            dt = 2 * ds / (speed + math.sqrt(speed * speed + 2 * acc * ds))
            success = False
            for _ in range(22):
                success, dx, dy, dz, ax, ay, az, phi1 = advance(
                    x, y, z, ux, uy, uz, dt, phi, (ex, ey, ez), ef, bf, resolve_cap
                )
                if success:
                    break
                dt *= 0.5
            if not success:
                event[k] = -8
                break
            peak_error = max(peak_error, abs(momentum_energy(ax, ay, az) - phi1 - ref))
            f, hit = first_hit(x, y, z, dx, dy, dz, parts)
            if z + dz < 0.0 and z + dz < sag(x + dx, y + dy) - 2e-15:
                left, right = 0.0, 1.0
                for _ in range(32):
                    mid = (left + right) / 2
                    if z + mid * dz < sag(x + mid * dx, y + mid * dy):
                        right = mid
                    else:
                        left = mid
                if right < f:
                    f, hit = right, -2
            if z + dz >= gun_exit_m and dz > 0.0 and (gun_exit_m - z) / dz < f:
                f, hit = (gun_exit_m - z) / dz, -1
            final = f <= 1.0
            frac = min(f, 1.0)
            if energy_audit is not None:
                dux, duy, duz = ax - ux, ay - uy, az - uz
                du2 = dux * dux + duy * duy + duz * duz
                turning = 0.0
                if du2 > 0.0:
                    turning = min(
                        frac, max(0.0, -(ux * dux + uy * duy + uz * duz) / du2)
                    )
                local_k = momentum_energy(
                    ux + turning * dux, uy + turning * duy, uz + turning * duz
                )
                contact_phi = phi1
                if frac < 1.0:
                    contact_phi = field_at(
                        x + frac * dx, y + frac * dy, z + frac * dz, ef
                    )[0]
                balance = ref + contact_phi
                minimum_k = min(minimum_k, local_k)
                minimum_balance = min(minimum_balance, balance)
                minimum_uz = min(minimum_uz, uz + frac * duz)
                audited_steps += 1
                invalid += int(not np.isfinite(local_k + balance + uz + frac * duz))
            if k < n_plot and dz > 0.0:
                while obs < len(z_plot) and z_plot[obs] <= z + frac * dz:
                    h = (z_plot[obs] - z) / dz
                    if 0 <= h <= frac:
                        paths[k, obs, 0] = x + h * dx
                        paths[k, obs, 1] = y + h * dy
                    obs += 1
            x += frac * dx
            y += frac * dy
            z += frac * dz
            if step_positions is not None:
                step_positions[it + 1] = (x, y, z)
            clock += frac * dt
            ux += frac * (ax - ux)
            uy += frac * (ay - uy)
            uz += frac * (az - uz)
            if station_z_m is not None and station_states is not None and (not final or hit == -1):
                # Never approximate momentum from the float32 display line.
                while station < len(station_z_m) - 1 and z >= station_z_m[station]:
                    _gun_station(station_states[k, station], x, y, z, ux, uy, uz, clock, ef, bf)
                    station += 1
                if final:
                    _gun_station(station_states[k, -1], x, y, z, ux, uy, uz, clock, ef, bf)
            max_radius = max(max_radius, np.hypot(x, y))
            phi = phi1
            if 0.0015 <= z <= 0.025:
                slowest = min(slowest, momentum_energy(ux, uy, uz))
            if final:
                event[k] = hit
                break
        state[k] = np.array(
            [x, y, z, ux, uy, uz, clock, peak_error, slowest, max_radius]
        )
        if energy_audit is not None:
            energy_audit[k, 0] = minimum_k
            energy_audit[k, 1] = minimum_balance
            energy_audit[k, 2] = minimum_uz
            energy_audit[k, 3] = audited_steps
            energy_audit[k, 4] = invalid
    return event, state, paths
