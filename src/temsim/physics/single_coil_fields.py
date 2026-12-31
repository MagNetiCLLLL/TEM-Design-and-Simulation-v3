"""Field-only adapter for editor particles in an air-core column."""

from dataclasses import replace
import math

from types import SimpleNamespace

from numba import njit
from temsim.physics.dynamic_transverse_coil import DynamicTransverseCoilPotential
from temsim.physics.dynamic_potential import DynamicPotentialSnapshot

import numpy as np

from temsim.physics.compiled_copper_instrument import (
    copper_instrument_batch, pack_copper_instrument_sources,
)
from temsim.physics.compiled_transverse_coil import (
    pack_transverse_potential, transverse_b_batch, transverse_vacuum_domain,
)
from temsim.physics.copper_coil_field_provider import CopperCoilAssemblyPotential
from temsim.physics.frozen_copper_coil_field import FrozenCopperCoilField
from temsim.physics.potential_snapshot import ElectromagneticPotentialSnapshot
from temsim.physics.lens_field_provider import _identity_registration
from temsim.physics.transverse_coil_field import (
    TransverseCoilPotential, transverse_potential_implementation_is_supported,
)


def _electric_samples(electric):
    """Use the original bilinear implementation inside its closed domain."""
    from .electric_potential_snapshot import ElectricPotentialSnapshot, _bilinear_native, _BILINEAR

    if (type(electric) is not ElectricPotentialSnapshot or _bilinear_native is None
            or electric.metadata["basis"] != _BILINEAR):
        return electric.sample
    arrays = electric.arrays
    r, z, volts = arrays["r"], arrays["z"], arrays["voltage"]
    bounds = electric.metadata["instrument_bounds_m"]
    limit, low, high = r[-1], max(z[0], 0.), z[-1]
    if bounds is not None:
        limit = min(limit, -bounds[0][0], -bounds[0][1], bounds[1][0], bounds[1][1])
        low, high = max(low, bounds[0][2]), min(high, bounds[1][2])

    def sample(points):
        x, y, axial = points[0]
        radius = np.hypot(x, y)
        if not (low < axial < high and radius < limit):
            return electric.sample(points)
        phi, field = _bilinear_native(points, np.array([radius]), r, z, volts)
        return {"phi_v": phi, "E_v_per_m": field}

    return sample


def fast_static_sampler(snapshot):
    """Return an exact B/E/phi sampler or decline an unsupported snapshot.

    Keep every electric source on the executed scalar interpolation law.
    Annular sources use the gun's existing order-preserving compiled kernels.
    A single refused query is re-evaluated with the original field providers.
    """
    if type(snapshot) is not ElectromagneticPotentialSnapshot:
        return None
    rounds, active, electric = [], [], []
    bore = float('inf')
    for row in snapshot.contributions:
        potential = row.potential
        if row.kind == "electric":
            electric.append(potential)
        elif type(potential) is CopperCoilAssemblyPotential and not active:
            rounds.append(SimpleNamespace(known_zero=False, provider=FrozenCopperCoilField(potential)))
        elif type(potential) is TransverseCoilPotential:
            if not any(potential.currents_a):
                # A zero drive still excludes the occupied pack. Use the exact
                # native interior-bore certificate without assembling nodes.
                if (not _identity_registration(potential.registration)
                        or not transverse_potential_implementation_is_supported(potential)):
                    return None
                bore = min(bore, .25 * potential.radial_support_m)
                continue
            packed = pack_transverse_potential(potential)
            if packed is None:
                return None
            active.append(packed)
        else:
            return None
    if not rounds or len(electric) != 1:
        return None
    copper = pack_copper_instrument_sources(rounds)
    if copper is None:
        return None
    scalar = _electric_samples(electric[0])

    def fallback(points):
        raw = snapshot.sample(points)
        return {key: raw[key] for key in ("B_t", "E_v_per_m", "phi_v")}

    def sample_fields(positions_m):
        points = np.asarray(positions_m)
        if points.dtype != np.float64 or points.shape != (1, 3):
            return fallback(points)
        x, y, _ = points[0]
        if max(abs(x), abs(y)) >= bore:
            return fallback(points)
        ok, magnetic = copper_instrument_batch(points, copper)
        if not ok:
            return fallback(points)
        for source in active:
            ok, value = transverse_b_batch(points, source)
            if not ok:
                return fallback(points)
            magnetic += value
        result = scalar(points)
        result["B_t"] = magnetic
        return result

    return sample_fields


@njit(cache=True, fastmath=False)
def _unit_fields(point, packed):
    """Use every winding quadrature node for both induction and Lorentz force."""
    nodes, weights, geometry, axis_zero = packed
    a, b = np.zeros(3), np.zeros(3)
    if not transverse_vacuum_domain(point, geometry, 0, len(geometry)):
        return False, a, b
    if axis_zero and point[0] == point[1] == 0.:
        return True, a, b
    for j in range(len(nodes)):
        dx = point[0]-nodes[j, 0]
        dy = point[1]-nodes[j, 1]
        dz = point[2]-nodes[j, 2]
        norm2 = (dx*dx+dz*dz)+dy*dy
        if not math.isfinite(norm2) or norm2 <= np.finfo(np.float64).tiny:
            return False, a, b
        inv = 1./math.sqrt(norm2)
        inv3 = inv/norm2
        wx, wy, wz = weights[j]
        a[0] += wx*inv
        a[1] += wy*inv
        a[2] += wz*inv
        b[0] += (wy*dz-wz*dy)*inv3
        b[1] += (wz*dx-wx*dz)*inv3
        b[2] += (wx*dy-wy*dx)*inv3
    return True, a, b


def _raster_line(coil):
    """Cache the fixed row, reference and derivative inside a single raster line.

    Evaluate the horizontal command at each RK stage at its absolute time.
    Line transitions, other waveforms and unresolved times use native guards.
    """
    if len(coil.drives) != 1 or coil.drives[0].kind != "raster":
        return None
    drive, = coil.drives
    gain = np.asarray(coil.current_gain_matrices_a_per_mrad[0]).T
    matrix = np.asarray(drive.matrix_mrad).T
    reference = drive.evaluate(coil.reference_time_s)[0]
    base = np.asarray(coil.base.currents_a)
    period = drive.period_s/drive.lines
    lower, upper = math.inf, -math.inf
    row = rate = None

    def evaluate(t):
        nonlocal lower, upper, row, rate
        if not (lower < t[0] < upper and np.spacing(abs(t[0])) < .25*period):
            drive.require_differentiable_time(t)
            _, left, right = drive._line_interval(t)
            row = drive._raster(t)[1][0]
            lower, upper = left[0], right[0]
            rate = drive.evaluate(t)[1] @ gain
        command = np.array([[2.*((t[0]-lower)/period)-1., row]]) @ matrix
        return base+(command-reference) @ gain, rate

    return evaluate


def single_coil_fields(sampler):
    """Prepare an aligned CPU winding sum for one electron only.

    The caller still integrates the original Lorentz equations on every RK
    stage and checks physical contacts and temporal discontinuities. Unsupported
    poses, backends, winding domains and waveforms retain the native provider.
    """
    if sampler.compiled is not None:
        return None
    static = fast_static_sampler(sampler.static_snapshot)
    if static is None:
        return None
    if type(sampler.snapshot) is not DynamicPotentialSnapshot:
        return static
    from .single_coil_harmonics import unit_sampler

    bases = []
    for coil in sampler.snapshot.dynamic_coils:
        if type(coil) is not DynamicTransverseCoilPotential:
            return None
        pair = [pack_transverse_potential(replace(coil.base, currents_a=v)) for v in ((1., 0.), (0., 1.))]
        if any(term is None for term in pair):
            return None
        bases.append((coil, [unit_sampler(term, _unit_fields) for term in pair], _raster_line(coil)))

    def fields(points, time_s):
        if points.shape != (1, 3) or points.dtype != np.float64 or np.shape(time_s) != (1,):
            return sampler.sample_fields(points, time_s)
        result = static(points)
        change = np.zeros_like(points)
        for coil, pair, raster in bases:
            if raster is None:
                for drive in coil.drives:
                    drive.require_differentiable_time(time_s)
                current, rate, _ = coil.coefficients(time_s)
            else:
                current, rate = raster(time_s)
            ok_x, ax, bx = pair[0](points[0])
            ok_y, ay, by = pair[1](points[0])
            if not ok_x or not ok_y:
                return sampler.sample_fields(points, time_s)
            result['B_t'][0] += bx*current[0, 0]+by*current[0, 1]
            induced = ax*rate[0, 0]+ay*rate[0, 1]
            result['E_v_per_m'][0] -= induced
            change[0] += induced
        result['dA_dt_t_m_per_s'] = change
        if not all(np.isfinite(v).all() for v in result.values()):
            raise ValueError("Non-finite single-electron field")
        return result

    return fields


def scalar_derivative(sample, snapshot, start_time):
    """Prepare a scalar RK stage for the aligned single-particle path.

    The caller certifies vacuum contact clearance independently at every
    trial stage. All time intervals ending outside this one smooth raster
    interval must be checked by the native guards.
    """
    from scipy.constants import c, e, m_e

    edge = snapshot.next_time_event(start_time)

    def evaluate(position, values, initial_energy, phi0, epoch, departure):
        x, y, sx, sy, elapsed, work = values
        t0, t = epoch+departure, epoch+(departure+elapsed)
        if not (start_time <= t0 <= t < edge and np.isfinite(t)):
            snapshot.require_time_interval(t0, t)
        fields = sample(np.array([[x, y, position]]), np.array([t]))
        kinetic = (initial_energy+fields["phi_v"][0]-phi0+work)*e
        if kinetic <= 0 or not np.isfinite(kinetic):
            raise ValueError("Unified ray left the positive-energy forward domain")
        norm = np.sqrt(1+sx*sx+sy*sy)
        p = np.sqrt(kinetic*(kinetic+2*m_e*c*c))/c
        pz = p/norm
        gamma_mass = (kinetic+m_e*c*c)/(c*c)
        bx, by, bz = fields["B_t"][0]
        ex, ey, ez = fields["E_v_per_m"][0]
        ax, ay, az = fields["dA_dt_t_m_per_s"][0]
        magnetic, electric = -e/pz, -e*gamma_mass/(pz*pz)
        return np.array([[sx, sy,
            magnetic*(sy*bz-(1+sx*sx)*by+sx*sy*bx)+electric*(ex-sx*ez),
            magnetic*((1+sy*sy)*bx-sx*bz-sx*sy*by)+electric*(ey-sy*ez),
            norm*gamma_mass/p, ax*sx+ay*sy+az]])

    return evaluate, edge
