"""Batched exact-stage RK4 on the captured forward air-core column.

Specialise the common aligned raster case. Failed range, contact or timing
guards decline the entire trial without publishing a partial trajectory.
"""
from collections import OrderedDict
from hashlib import sha256
from threading import RLock
from types import SimpleNamespace

import numpy as np
from numba import njit, get_num_threads
from concurrent.futures import ThreadPoolExecutor
from scipy.constants import c, e, m_e

from .coil_axis_grid import axis_grid, axis_b
from .compiled_copper_instrument import pack_copper_instrument_sources
from .copper_coil_field_provider import CopperCoilAssemblyPotential
from .electric_potential_snapshot import ElectricPotentialSnapshot, _BILINEAR
from .frozen_copper_coil_field import FrozenCopperCoilField
from .lens_field_provider import _identity_registration
from .single_coil_grid import dynamic_grid, dynamic_field, raster_interval
from .transverse_coil_field import TransverseCoilPotential, transverse_potential_implementation_is_supported
from .unified_particle_contacts import _native_contact

_LOCK = RLock()
_GRIDS = OrderedDict()
_MAX_GRID_BYTES = 2400 * 1024**2


def _planes(z):
    lower, upper = z[:-1]*.001, z[1:]*.001
    middle = lower+(upper-lower)/2.
    first, last = np.nextafter(lower, upper), np.nextafter(upper, lower)
    middle = np.where(middle == lower, first, np.where(middle == upper, last, middle))
    q = np.column_stack((first, middle, last))
    # Actual RK stage coordinates. Even adjacent one-sided endpoint
    # evaluations remain distinct. A sub-ULP interval can reverse them.
    return np.ascontiguousarray(q).reshape(-1)


def _guard_unpowered(planes, radius_squared, windings):
    """Restrict the vacuum to the inner bore within each aligned, idle pack.

    No current flows here. A saddle needs radius >= its inner radius and
    a rectangular winding needs at least that much radial projection.
    At the pack or bore boundary decline the trial for native checking.
    This geometry test never shortens the tails of an energised drive.
    """
    pad = 1.e-10  # m, wider than the domain roundoff guard
    for winding in windings:
        start, stop = np.asarray(winding.native_support_mm)*.001
        overlap = (planes >= start-pad) & (planes <= stop+pad)
        free = max(0., winding.radial_support_m-pad)
        radius_squared[overlap] = np.minimum(radius_squared[overlap], free*free)


def _prepared(sampler, z, time):
    snap = sampler.snapshot
    stationary = snap is sampler.static_snapshot
    interval = (-np.inf, np.inf) if stationary else raster_interval(snap, time)
    if interval is None or sampler.compiled is not None:
        return None
    key = snap.numerical_digest, interval, sha256(np.ascontiguousarray(z)).digest()
    with _LOCK:
        if key in _GRIDS:
            _GRIDS.move_to_end(key)
            return _GRIDS[key][0]
    electric = None
    rounds = []
    unpowered = []
    for row in sampler.static_snapshot.contributions:
        potential = row.potential
        if row.kind == "electric" and electric is None:
            if type(potential) is not ElectricPotentialSnapshot or potential.metadata["basis"] != _BILINEAR:
                return None
            electric = potential
        elif type(potential) is CopperCoilAssemblyPotential:
            rounds.append(SimpleNamespace(known_zero=False, provider=FrozenCopperCoilField(potential)))
        elif (type(potential) is TransverseCoilPotential and not any(potential.currents_a)
              and _identity_registration(potential.registration)
              and transverse_potential_implementation_is_supported(potential)):
            unpowered.append(potential)
        else:
            return None
    copper = pack_copper_instrument_sources(rounds)
    if not rounds or copper is None or electric is None:
        return None
    r, axial, voltage = (electric.arrays[k] for k in ("r", "z", "voltage"))
    limit, low, high = r[-1], max(axial[0], 0.), axial[-1]
    bounds = electric.metadata["instrument_bounds_m"]
    if bounds is not None:
        limit = min(limit, -bounds[0][0], -bounds[0][1], bounds[1][0], bounds[1][1])
        low, high = max(low, bounds[0][2]), min(high, bounds[1][2])
    if not (low <= .001*z[0] < .001*z[-1] <= high) or not limit > 0:
        return None
    q = _planes(z)
    if len(q) > 105_000:
        return None
    if stationary:
        dynamic = np.full(len(q), limit**2), np.empty((0, 153, 9))
    else:
        dynamic = dynamic_grid(snap, q, interval[0], limit)
    if dynamic is None:
        return None
    _guard_unpowered(q, dynamic[0], unpowered)
    axis = axis_grid(copper, q)
    electric_table = r, axial, voltage
    table = q, axis, dynamic, electric_table, interval
    size = sum(a.nbytes for a in (*axis, *dynamic, q))
    with _LOCK:
        _GRIDS[key] = (table, size)
        while sum(row[1] for row in _GRIDS.values()) > _MAX_GRID_BYTES:
            _GRIDS.popitem(last=False)
    return table


@njit(cache=True, nogil=True)
def _electric(x, y, z, table):
    r, axial, voltage = table
    radius = np.hypot(x, y)
    i = min(max(np.searchsorted(r, radius, side="right")-1, 0), len(r)-2)
    j = min(max(np.searchsorted(axial, z, side="right")-1, 0), len(axial)-2)
    ds, dz = r[i+1]**2-r[i]**2, axial[j+1]-axial[j]
    u, v = (radius**2-r[i]**2)/ds, (z-axial[j])/dz
    a, b, c0, d = voltage[i, j], voltage[i+1, j], voltage[i, j+1], voltage[i+1, j+1]
    bottom, top = a+u*(b-a), c0+u*(d-c0)
    phi = bottom+v*(top-bottom)
    derivative = ((1-v)*(b-a)+v*(d-c0))/ds
    return phi, -2*x*derivative, -2*y*derivative, -(top-bottom)/dz


def _geometry(contacts, z):
    lower, upper = z[:-1]*.001, z[1:]*.001
    enabled = ~((upper[:, None] < contacts.axial_lower_m) | (lower[:, None] > contacts.axial_upper_m))
    which = np.nonzero(enabled)[1]
    ends = np.r_[0, enabled.sum(axis=1).cumsum()]
    clearance = np.min(np.where(enabled, contacts.radii_mm*.001*(1.-1.e-12), np.inf), axis=1, initial=np.inf)
    return (contacts.origins_mm, contacts.lower_mm, contacts.upper_mm, contacts.radii_mm, contacts.aperture,
            contacts.native, which, ends, clearance**2)


@njit(cache=True, nogil=True)
def _contact(index, x0, y0, z0, x, y, z, geometry):
    origins, lower, upper, radii, aperture, native, which, ends, clearance = geometry
    if max(x0*x0+y0*y0, x*x+y*y) < clearance[index]:
        return np.inf, -1
    start = np.array([[x0*1000., y0*1000., z0*1000.]])
    end = np.array([[x*1000., y*1000., z*1000.]])
    frac, ids, ambiguous = _native_contact(start, end, origins, lower, upper, radii,
                                            aperture, native, which[ends[index]:ends[index+1]])
    if ambiguous.any():
        return np.nan, -1
    return frac[0], ids[0]


@njit(cache=True, nogil=True)
def _include(bounds, x, y, z):
    bounds[0, 0] = min(bounds[0, 0], x)
    bounds[0, 1] = min(bounds[0, 1], y)
    bounds[0, 2] = min(bounds[0, 2], z)
    bounds[1, 0] = max(bounds[1, 0], x)
    bounds[1, 1] = max(bounds[1, 1], y)
    bounds[1, 2] = max(bounds[1, 2], z)


@njit(cache=True, nogil=True)
def _rk(i, z, fields, geometry, values, clock, energy, phi0, bounds):
    q, axis, dynamic, electric_table, interval = fields
    lower, upper = z[i]*.001, z[i+1]*.001
    h = upper-lower
    x0, y0 = values[0], values[1]
    v = values.copy()
    accum = np.empty(6)
    for stage in range(4):
        j = 3*i+(0 if stage == 0 else 2 if stage == 3 else 1)
        x, y, sx, sy, elapsed, work = v
        axial = q[j]
        _include(bounds, x, y, axial)
        fraction, _ = _contact(i, x0, y0, lower, x, y, axial, geometry)
        if np.isnan(fraction):
            return False
        if fraction < 1.:
            dx = dy = rate = induced = 0.
        else:
            t = clock[0]+(clock[1]+elapsed)
            if not (interval[0] < t < interval[1] and x*x+y*y < dynamic[0][j]):
                return False
            ok, bx, by, bz = axis_b(x, y, j, axis)
            if not ok:
                return False
            dbx = dby = dbz = ax = ay = az = 0.
            if len(dynamic[1]):
                dbx, dby, dbz, ax, ay, az = dynamic_field(x, y, t-interval[0], dynamic[1][j])
            phi, ex, ey, ez = _electric(x, y, axial, electric_table)
            kinetic = (energy+phi-phi0+work)*e
            if not kinetic > 0. or not np.isfinite(kinetic):
                return False
            norm = np.sqrt(1+sx*sx+sy*sy)
            p = np.sqrt(kinetic*(kinetic+2*m_e*c*c))/c
            pz = p/norm
            mass = (kinetic+m_e*c*c)/(c*c)
            magnetic, electric = -e/pz, -e*mass/(pz*pz)
            bx, by, bz = bx+dbx, by+dby, bz+dbz
            ex, ey, ez = ex-ax, ey-ay, ez-az
            dx = magnetic*(sy*bz-(1+sx*sx)*by+sx*sy*bx)+electric*(ex-sx*ez)
            dy = magnetic*((1+sy*sy)*bx-sx*bz-sx*sy*by)+electric*(ey-sy*ez)
            rate, induced = norm*mass/p, ax*sx+ay*sy+az
        derivative = sx, sy, dx, dy, rate, induced
        for k in range(6):
            if stage == 0:
                accum[k] = derivative[k]
                v[k] = values[k]+h*derivative[k]/2
            elif stage < 3:
                accum[k] += 2*derivative[k]
                v[k] = values[k]+(h*derivative[k]/2 if stage == 1 else h*derivative[k])
            else:
                values[k] += h*(accum[k]+derivative[k])/6
    return values[4] >= 0 and clock[0]+clock[1]+values[4] < interval[1]


@njit(cache=True, nogil=True)
def _particle(ray, first, stop, mesh, fields, geometry, incoming, stage, output):
    z, rows, cp = mesh
    epoch, energy, phi0 = incoming
    phase, times, active, blocked, owners, bounds = stage
    history, clocks, energies, cp_work, cp_active, cp_boxes = output
    t, v, box = times[ray], phase[ray], bounds[ray]
    for i in range(first, stop):
        row = rows[i]
        if row >= 0:
            history[row, ray, :] = v[:4]
            clocks[row, ray] = t
            if active[ray]:
                phi = _electric(v[0], v[1], z[i]*.001, fields[3])[0]
                energies[row, ray] = energy[ray]+phi-phi0[ray]+v[5]
        if cp[i] >= 0:
            j = cp[i]
            cp_work[j, ray], cp_active[j, ray] = v[5], active[ray]
            cp_boxes[j, ray] = box
        if not active[ray] or i == len(z)-1:
            continue
        x, y = v[0], v[1]
        v[4] = 0.
        if not _rk(i, z, fields, geometry, v, (epoch, t), energy[ray], phi0[ray], box):
            return i+1
        t += v[4]
        _include(box, v[0], v[1], z[i+1]*.001)
        fraction, owner = _contact(i, x, y, z[i]*.001, v[0], v[1], z[i+1]*.001, geometry)
        if np.isnan(fraction):
            return i+1
        if owner >= 0:
            active[ray] = False
            blocked[ray] = z[i]+(z[i+1]-z[i])*fraction
            owners[ray] = owner
            if fraction == 1. and rows[i+1] >= 0:
                phi = _electric(v[0], v[1], z[i+1]*.001, fields[3])[0]
                energies[rows[i+1], ray] = energy[ray]+phi-phi0[ray]+v[5]
    times[ray] = t
    return 0


@njit(cache=True, nogil=True)
def _group(a, b, first, stop, mesh, fields, geometry, incoming, stage, output, failures):
    for ray in range(a,b):
        failures[ray] = _particle(ray, first, stop, mesh, fields, geometry, incoming, stage, output)


def advance(sampler, z, contacts, epoch, current, times, active, energy, phi0, entrance, work, blocked,
            labels, swept, rows, cp_index, history, clocks, energies, cp_work, cp_active, cp_bounds,
            check, progress, *, allow_cuda=False):
    if (len(z) < 12 or not active.any() or not np.all(contacts.native)
            or np.any(contacts.origins_mm[:, :2]) or len(z) > 35_001):
        return False
    fields = _prepared(sampler, z, epoch+times[active].min())
    if fields is None:
        return False
    if entrance:
        scalar = next(row.potential for row in sampler.static_snapshot.contributions if row.kind == "electric")
        points = np.column_stack((current[active, :2], np.full(active.sum(), z[0]*.001)))
        phi0[active] = scalar.sample(points)["phi_v"]
    geometry = _geometry(contacts, z)
    cp = np.full(len(z), -1, dtype=np.int64)
    cp[cp_index] = np.arange(len(cp_index))
    n = len(current)
    mesh = z, rows, cp
    initial = epoch, energy, phi0
    owners = np.full(n, -1, dtype=np.int64)
    stage = (np.column_stack((current, np.zeros(n), work)), times.copy(), active.copy(),
             blocked.copy(), owners, np.tile(swept, (n, 1, 1)))
    boxes = np.empty((len(cp_index), n, 2, 3))
    output = history, clocks, energies, cp_work, cp_active, boxes
    failures = np.zeros(n, dtype=np.int64)
    gpu = False
    if allow_cuda and n >= 128:
        from .single_coil_cuda import try_cuda
        gpu = try_cuda(mesh, fields, geometry, initial, stage, output, check, progress)
    block = 2048 if n < 16 else 384
    next_progress = 0
    workers = min(12, get_num_threads(), max(1,n//8))
    stride = (n+workers-1)//workers
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for i in range(0, 0 if gpu else len(z), block):
            check()
            stop = min(i+block, len(z))
            args = i, stop, mesh, fields, geometry, initial, stage, output, failures
            if workers == 1:
                _group(0, n, *args)
            else:
                jobs = [pool.submit(_group, a, min(a+stride,n), *args) for a in range(0, n, stride)]
                for job in jobs:
                    job.result()
            if failures.any():
                energies[1:] = np.nan
                return False
            if i >= next_progress:
                progress(i)
                next_progress = i+len(z)//50
    blocked[:] = stage[3]
    for index in np.flatnonzero(owners >= 0):
        labels[index] = contacts.rows[owners[index]][0]
    cp_bounds[:, 0] = boxes[:, :, 0].min(axis=1)
    cp_bounds[:, 1] = boxes[:, :, 1].max(axis=1)
    return "CUDA GPU" if gpu else "CPU"
