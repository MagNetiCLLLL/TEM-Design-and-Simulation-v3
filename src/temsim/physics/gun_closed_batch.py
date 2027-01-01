"""Batched closed-cathode discrete-gradient gun transport.

Use the original binary64 field, convergence test, three-step error control,
and one clock per emitted slice. Stop before publishing any segment that
may contain a contact. The existing Python geometry owns the final decision.
"""

import math

import numpy as np
from numba import njit

from temsim.optics.electron_gun.tracing import (
    GEOMETRY_IMPLICIT_TOLERANCE,
    GEOMETRY_MOMENTUM_NORM_FLOOR,
    GEOMETRY_STEP_MAXIMUM_RETRIES,
    GEOMETRY_TOTAL_RELATIVE_MOMENTUM,
    GEOMETRY_TRANSVERSE_MOMENTUM_FLOOR_FRACTION,
    GEOMETRY_TRANSVERSE_RELATIVE_MOMENTUM,
    GEOMETRY_XY_ABSOLUTE_POSITION_M,
    GEOMETRY_XY_RELATIVE_POSITION,
    GEOMETRY_XYZ_ABSOLUTE_POSITION_M,
    GEOMETRY_XYZ_RELATIVE_STEP,
)

from .compiled_magnetic_field import compiled_magnetic_field
from .discrete_gradient import MAXIMUM_ITERATIONS, NORMALIZED_MOMENTUM_FLOOR
from .gun_transport_domain import bounded_gun_time_step
from .gun_vector_field import evaluate as _magnetic_group, scratch as _scratch
from .relativistic_lorentz import ELECTRON_MASS_KG as M
from .relativistic_lorentz import ELEMENTARY_CHARGE_C as E
from .relativistic_lorentz import SPEED_OF_LIGHT_M_PER_S as C
from .relativistic_lorentz import RelativisticPhaseSpace
from .round_tables import gun_table_field

MC = M * C


@njit(cache=True, inline="always")
def _interval(nodes, x, i):
    if nodes[i] <= x < nodes[i + 1]:
        return i
    if i + 2 < len(nodes) and nodes[i + 1] <= x < nodes[i + 2]:
        return i + 1
    return min(len(nodes) - 2, np.searchsorted(nodes, x, side="right") - 1)


@njit(cache=True, nogil=True)
def _electric(x, y, z, i, j, grid):
    # ClosedGunField. Use the compiled step's summation order for DG values
    # and the setup field's top-bottom difference for the impulse limiter.
    r, axial, voltage = grid
    radius = np.hypot(x, y)
    if radius > r[-1] or z > axial[-1]:
        raise ValueError("Requested position is outside the solved gun field")
    if z < 0.0:
        return 0.0, 0.0, 0.0, 0.0, 0.0, i, j
    i, j = _interval(r, radius, i), _interval(axial, z, j)
    width = r[i + 1] * r[i + 1] - r[i] * r[i]
    dz = axial[j + 1] - axial[j]
    u, v = (radius * radius - r[i] * r[i]) / width, (z - axial[j]) / dz
    a, b, c, d = voltage[i, j], voltage[i + 1, j], voltage[i, j + 1], voltage[i + 1, j + 1]
    potential = (1 - u) * (1 - v) * a + u * (1 - v) * b + (1 - u) * v * c + u * v * d
    gs, gz = ((1 - v) * (b - a) + v * (d - c)) / width, ((1 - u) * (c - a) + u * (d - b)) / dz
    return potential, -2 * x * gs, -2 * y * gs, -gz, -((c + u * (d - c)) - (a + u * (b - a))) / dz, i, j


@njit(cache=True, nogil=True)
def _update(ux, uy, uz, gamma_sum, dx, dy, dz, ex, ey, ez, bx, by, bz, phi0, phi1, dt):
    # Scalar version of discrete_gradient_update. Avoid allocating a
    # zero-dimensional array in np.where for every implicit iteration.
    length2 = dx * dx + dy * dy + dz * dz
    work = ex * dx + ey * dy + ez * dz
    delta = phi1 - phi0
    resolution = 64.0 * np.finfo(np.float64).eps * max(abs(phi0), abs(phi1), 1.0)
    if length2 > 0.0 and abs(delta) + abs(work) > resolution:
        correction = (delta + work) / length2
        ex, ey, ez = ex - correction * dx, ey - correction * dy, ez - correction * dz
    alpha = -E * dt / MC
    scale = alpha * C / gamma_sum
    tx, ty, tz = scale * bx, scale * by, scale * bz
    ax, ay, az = 2.0 * ux + alpha * ex, 2.0 * uy + alpha * ey, 2.0 * uz + alpha * ez
    dot = ax * tx + ay * ty + az * tz
    denominator = 1.0 + tx * tx + ty * ty + tz * tz
    return (
        (ax + ay * tz - az * ty + tx * dot) / denominator - ux,
        (ay + az * tx - ax * tz + ty * dot) / denominator - uy,
        (az + ax * ty - ay * tx + tz * dot) / denominator - uz,
    )


@njit(cache=True, inline="always")
def _norm(x, y, z):
    return math.sqrt(x * x + y * y + z * z)


@njit(cache=True, inline="always")
def _displacement(out, stage, dt, k):
    ux, uy, uz = stage[k, 0], stage[k, 1], stage[k, 2]
    a, b, d = out[k, 3], out[k, 4], out[k, 5]
    g = math.sqrt(1.0 + (a * a + b * b + d * d)) + stage[k, 3]
    return g, dt * (C * (a + ux) / g), dt * (C * (b + uy) / g), dt * (C * (d + uz) / g)


@njit(nogil=True)
def _dg(q, out, dt, field, idx, stage, magnetic, buf=None):
    grid, table = field
    n = len(q)
    for k in range(n):
        x, y, z = q[k, 0], q[k, 1], q[k, 2]
        ux, uy, uz = q[k, 3] / MC, q[k, 4] / MC, q[k, 5] / MC
        phi, ex, ey, ez, _, i, j = _electric(x, y, z, idx[k, 0], idx[k, 1], grid)
        idx[k, 0], idx[k, 1] = i, j
        stage[k, 0], stage[k, 1], stage[k, 2] = ux, uy, uz
        stage[k, 3], stage[k, 4] = math.sqrt(1.0 + (ux * ux + uy * uy + uz * uz)), phi
        stage[k, 5] = _norm(ux, uy, uz)
        out[k, 3], out[k, 4], out[k, 5] = (
            ux - E * dt / MC * ex,
            uy - E * dt / MC * ey,
            uz - E * dt / MC * ez,
        )
    for _ in range(MAXIMUM_ITERATIONS):
        error = 0.0
        if buf is not None:
            # Stage the identical midpoint fields without changing the common
            # clock, implicit-iteration stopping criterion or particle order.
            for k in range(n):
                g, dx, dy, dz = _displacement(out, stage, dt, k)
                buf[3, k], buf[4, k], buf[5, k], buf[6, k] = dx, dy, dz, g
                x, y, z = q[k, 0], q[k, 1], q[k, 2]
                buf[0, k] = 0.5 * (x + (x + dx))
                buf[1, k] = 0.5 * (y + (y + dy))
                buf[2, k] = 0.5 * (z + (z + dz))
            _magnetic_group(buf, table)
        for k in range(n):
            x, y, z = q[k, 0], q[k, 1], q[k, 2]
            ux, uy, uz = stage[k, 0], stage[k, 1], stage[k, 2]
            a, b, d = out[k, 3], out[k, 4], out[k, 5]
            if buf is None:
                g, dx, dy, dz = _displacement(out, stage, dt, k)
            else:
                dx, dy, dz, g = buf[3, k], buf[4, k], buf[5, k], buf[6, k]
            x1, y1, z1 = x + dx, y + dy, z + dz
            xm, ym, zm = 0.5 * (x + x1), 0.5 * (y + y1), 0.5 * (z + z1)
            phi, ex, ey, ez, __, i, j = _electric(xm, ym, zm, idx[k, 0], idx[k, 1], grid)
            idx[k, 0], idx[k, 1] = i, j
            if buf is None:
                good, bx, by, bz = magnetic(xm, ym, zm, table)
                if not good:
                    raise ValueError("Gun field table miss")
            else:
                bx, by, bz = buf[0, k], buf[1, k], buf[2, k]
            phi1 = _electric(x1, y1, z1, i, j, grid)[0]
            ax, ay, az = _update(ux, uy, uz, g, dx, dy, dz, ex, ey, ez, bx, by, bz, stage[k, 4], phi1, dt)
            if not (math.isfinite(ax) and math.isfinite(ay) and math.isfinite(az)):
                raise ValueError("Non-finite discrete-gradient iteration")
            out[k, 0], out[k, 1], out[k, 2] = x1, y1, z1
            out[k, 3], out[k, 4], out[k, 5] = ax, ay, az
            scale = max(stage[k, 5], _norm(ax, ay, az), NORMALIZED_MOMENTUM_FLOOR)
            error = max(error, _norm(ax - a, ay - b, az - d) / scale)
        if error <= GEOMETRY_IMPLICIT_TOLERANCE:
            for k in range(n):
                out[k, 3] *= MC
                out[k, 4] *= MC
                out[k, 5] *= MC
            return True
    return False


@njit(cache=True, nogil=True)
def _ratio(q, full, fine):
    pe, te, xe, ye, step = 0.0, 0.0, 0.0, 0.0, 0.0
    for k in range(len(q)):
        x, y, z, px, py, pz = fine[k]
        dx, dy, dz = x - full[k, 0], y - full[k, 1], z - full[k, 2]
        ax, ay, az = px - full[k, 3], py - full[k, 4], pz - full[k, 5]
        scale = max(_norm(px, py, pz), GEOMETRY_MOMENTUM_NORM_FLOOR)
        trans = max(math.sqrt(px * px + py * py), scale * GEOMETRY_TRANSVERSE_MOMENTUM_FLOOR_FRACTION)
        pe = max(pe, _norm(ax, ay, az) / scale)
        te = max(te, math.sqrt(ax * ax + ay * ay) / trans)
        xe = max(xe, _norm(dx, dy, dz))
        step = max(step, _norm(x - q[k, 0], y - q[k, 1], z - q[k, 2]))
        ye = max(
            ye,
            math.sqrt(dx * dx + dy * dy)
            / (GEOMETRY_XY_ABSOLUTE_POSITION_M + GEOMETRY_XY_RELATIVE_POSITION * math.sqrt(x * x + y * y)),
        )
    return max(
        pe / GEOMETRY_TOTAL_RELATIVE_MOMENTUM,
        te / GEOMETRY_TRANSVERSE_RELATIVE_MOMENTUM,
        xe / max(GEOMETRY_XYZ_ABSOLUTE_POSITION_M, step * GEOMETRY_XYZ_RELATIVE_STEP),
        ye,
    )


@njit(cache=True, nogil=True)
def _cap(q, field, idx, step, supports, upper):
    grid, _ = field
    vmax, low, high, impulse = 1.0, math.inf, -math.inf, math.inf
    for k in range(len(q)):
        x, y, z, px, py, pz = q[k]
        psq = px * px + py * py + pz * pz
        vmax = max(vmax, pz / (math.sqrt(1.0 + psq / (MC**2)) * M))
        low, high = min(low, z), max(high, z)
        _, ex, ey, _, ez, i, j = _electric(x, y, z, idx[k, 0], idx[k, 1], grid)
        idx[k, 0], idx[k, 1] = i, j
        strength = _norm(ex, ey, ez)
        if strength > 0.0:
            impulse = min(impulse, 0.025 * math.sqrt(psq) / (E * strength))
    for start, end in supports:
        if low * 1000.0 <= end and high * 1000.0 >= start:
            step = min(step, (end - start) / 16.0)
        elif high * 1000.0 < start:
            step = min(step, max(start - high * 1000.0, 1.0e-10))
    return min(impulse, bounded_gun_time_step(upper, high, step * 0.001 / vmax))


@njit(cache=True, nogil=True)
def _event(q, fine, bores, planes):
    low, high, radial = math.inf, -math.inf, 0.0
    for k in range(len(q)):
        z, z1 = q[k, 2], fine[k, 2]
        if z1 < 0.0:
            return True
        for plane in planes:
            if z <= plane <= z1:
                return True
        low, high = min(low, z, z1), max(high, z, z1)
        radial = max(radial, q[k, 0] ** 2 + q[k, 1] ** 2, fine[k, 0] ** 2 + fine[k, 1] ** 2)
    for start, end, r2 in bores:
        if start <= high and end >= low and radial >= r2:
            return True
    return False


@njit(nogil=True)
def _run(q, clock, suggestion, limit, field, step, supports, upper, bores, planes, magnetic):
    full, half, fine = np.empty_like(q), np.empty_like(q), np.empty_like(q)
    stage, idx = np.empty_like(q), np.zeros((len(q), 2), dtype=np.int64)
    buf = _scratch(q, field[1])
    for step_index in range(limit):
        dt = min(suggestion, _cap(q, field, idx, step, supports, upper))
        if not (math.isfinite(dt) and dt > 0.0 and clock + dt > clock):
            raise ValueError("Step must advance a finite population clock")
        for attempt in range(GEOMETRY_STEP_MAXIMUM_RETRIES):
            if (
                _dg(q, full, dt, field, idx, stage, magnetic, buf)
                and _dg(q, half, 0.5 * dt, field, idx, stage, magnetic, buf)
                and _dg(half, fine, 0.5 * dt, field, idx, stage, magnetic, buf)
            ):
                ratio = _ratio(q, full, fine)
                if ratio <= 1.0:
                    break
            dt *= 0.5
        else:
            raise ValueError("Discrete-gradient Lorentz iteration did not converge")
        gain = 1.0
        if attempt == 0 and ratio < 0.9**3:
            gain = 1.25 if ratio <= (0.9 / 1.25) ** 3 else 0.9 * math.exp(-math.log(ratio) / 3.0)
        suggestion = dt * gain
        if step_index + 1 == limit or _event(q, fine, bores, planes):
            return q, fine, clock, dt, suggestion, step_index + 1
        clock += dt
        q, fine = fine, q
    raise ValueError("Invalid gun step budget")


@njit(cache=True, nogil=True)
def _thin(x, y, z, table):
    records, terms = table
    if len(records) == 0 or z < records[0, 2]:
        return True, 0.0, 0.0, 0.0
    _, b = compiled_magnetic_field((x, y, z), records, terms, False)
    return True, b[0], b[1], b[2]


def _limits(gun, liner):
    from temsim.extractor_geometry import ExtractorContour

    rows = []

    def add(start, stop, radius):
        rows.append((start - 0.000000000001, stop + 0.000000000001, max(radius - 1.0e-12, 0.0) ** 2))

    for component in gun.bore_components:
        annuli = getattr(component, "_outer_annuli", ())
        if annuli:
            for r in annuli:
                add(r.start_mm * 0.001, r.stop_mm * 0.001, r.inner_radius_mm * 0.001)
        elif component is gun.extractor:
            for start, stop, radius, _ in ExtractorContour.from_component(component).annuli_mm:
                add(start * 0.001, stop * 0.001, radius * 0.001)
        else:
            centre = component.mechanical_center_from_tip_mm * 0.001
            half = component.mechanical_length_mm * 0.0005
            add(centre - half, centre + half, component.mechanical_clear_bore_diameter_mm * 0.0005)
    for r in getattr(gun, "_gun_rear_parts", ()):
        add(r["start_mm"] * 0.001, r["stop_mm"] * 0.001, r["inner_mm"] * 0.001)
    for r in liner:
        add(r["start_m"], r["stop_m"], r["inner_m"])
    return np.array(rows).reshape((-1, 3))


@njit(nogil=True)
def _pair(q, dt, field, magnetic):
    half, result = np.empty_like(q), np.empty_like(q)
    stage, idx = np.empty_like(q), np.zeros((1, 2), dtype=np.int64)
    if not (
        _dg(q, half, dt, field, idx, stage, magnetic) and _dg(half, result, dt, field, idx, stage, magnetic)
    ):
        raise ValueError("Discrete-gradient Lorentz iteration did not converge")
    return result


# Disk cache keys must contain data only. A Numba dispatcher passed as
# an argument has a process-local identity. Re-serializing stale weak
# references in its cache index can abort an entire gun worker pool.
# Cache the four entry points with the field evaluator bound statically.
@njit(cache=True, nogil=True)
def _run_copper(q, clock, suggestion, limit, field, step, supports, upper, bores, planes):
    return _run(q, clock, suggestion, limit, field, step, supports, upper, bores, planes, _copper)


@njit(cache=True, nogil=True)
def _run_thin(q, clock, suggestion, limit, field, step, supports, upper, bores, planes):
    return _run(q, clock, suggestion, limit, field, step, supports, upper, bores, planes, _thin)


@njit(cache=True, nogil=True)
def _pair_copper(q, dt, field):
    return _pair(q, dt, field, _copper)


@njit(cache=True, nogil=True)
def _pair_thin(q, dt, field):
    return _pair(q, dt, field, _thin)


class _Execution:
    def __init__(self, gun, electric, table, magnetic):
        self.field = (electric.r, electric.z, electric.voltage), table
        self.step = float(gun.trace_step_mm)
        self.supports = np.asarray(
            [pair for pair in gun._instrument_magnetic_supports_mm if math.isfinite(pair[0])], dtype=float
        ).reshape((-1, 2))
        self.upper = float(gun._instrument_magnetic_query_upper_m)
        self.bores = _limits(gun, electric.request["grounded_liner"])
        self.planes = np.array([gun.dpa_aperture.z_mm, gun.c1_aperture.z_mm, gun.exit_plane_z_mm]) * 0.001
        if magnetic is _copper:
            self.run, self.pair = _run_copper, _pair_copper
        elif magnetic is _thin:
            self.run, self.pair = _run_thin, _pair_thin
        else:
            raise ValueError("Unsupported gun field evaluator")
        self.suggestion = self.last = math.inf
        self.count = None

    def crossing(self, plane, position, momentum, time, duration):
        from scipy.optimize import brentq

        q = np.concatenate((position, momentum)).reshape((1, 6))
        cache = {0.0: q}

        def residual(fraction):
            if fraction not in cache:
                cache[fraction] = self.pair(q, 0.5 * duration * fraction, self.field)
            return float(cache[fraction][0, 2] - plane)

        fraction = brentq(residual, 0.0, 1.0, xtol=1.0e-12)
        row = cache[fraction]
        half = 0.5 * duration * fraction
        return RelativisticPhaseSpace(row[:, :3].copy(), row[:, 3:].copy(), time + half + half)

    def advance(self, phase, active, limit):
        q = np.column_stack((phase.position_m[active], phase.momentum_kg_m_per_s[active]))
        changed = self.count is not None and self.count != len(q)
        suggestion = self.last if changed else self.suggestion
        old, new, stamp, self.last, self.suggestion, steps = self.run(
            q,
            phase.time_s,
            suggestion,
            1 if changed else limit,
            self.field,
            self.step,
            self.supports,
            self.upper,
            self.bores,
            self.planes,
        )
        if changed:
            self.suggestion = self.last
        self.count = len(q)
        x0, p0 = phase.position_m.copy(), phase.momentum_kg_m_per_s.copy()
        x1, p1 = x0.copy(), p0.copy()
        x0[active], p0[active] = old[:, :3], old[:, 3:]
        x1[active], p1[active] = new[:, :3], new[:, 3:]
        return RelativisticPhaseSpace(x1, p1, stamp + self.last), x0, p0, stamp, self.last, steps


def prepare(gun, electric, magnetic):
    from temsim.optics.electron_gun.field_emission import FieldEmissionGun

    from .closed_gun_field import ClosedGunField
    from .compiled_magnetic_field import prepare_compiled_magnetic_sources
    from .grounded_particle_step import _INSTRUMENT_FIELD_METHOD
    from .instrument_magnetic import InstrumentMagneticField

    if (
        type(gun) is not FieldEmissionGun
        or type(electric) is not ClosedGunField
        or not getattr(electric, "compiled_particle_steps", True)
        or not hasattr(gun, "_instrument_magnetic_supports_mm")
        or gun.monochromator_installed
        or "integration_step_mm_at" in vars(gun)
        or type(magnetic) is not InstrumentMagneticField
        or getattr(magnetic.field_at_global_positions_t, "__func__", None) is not _INSTRUMENT_FIELD_METHOD
        or any(
            k in vars(electric)
            for k in (
                "field_at_global_positions_v_per_m",
                "potential_v_at_global_positions",
                "potential_rise_v_at_global_positions",
                "_interpolate",
                "interpolate",
                "tip_material_mask",
            )
        )
    ):
        return None
    packed = prepare_compiled_magnetic_sources(magnetic._sources)
    if packed is not None:
        sources, terms = packed
        records = sources[sources[:, 2] <= gun._instrument_magnetic_query_upper_m]
        if len(records) > 0 and records[0, 2] != records[:, 2].min():
            return None
        return _Execution(gun, electric, (records, terms), _thin)
    from .round_tables import pack_gun_table

    table = pack_gun_table(magnetic._sources)
    return None if table is None else _Execution(gun, electric, table, _copper)


@njit(cache=True, nogil=True)
def _copper(x, y, z, table):
    return gun_table_field(x, y, z, *table)
