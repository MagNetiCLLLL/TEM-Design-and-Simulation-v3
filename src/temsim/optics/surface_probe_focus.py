"""Measure a tip-origin incident particle probe at the specimen upper surface.

Z increases downstream. Sample Z is the centre; the entrance is Z-t/2.
Full-precision transport checkpoints, not plotted coordinates, define focus.
The three focus planes are all upstream of (or exactly on) the material.
This module does not calculate diffraction or infer a wave-optical probe size.
"""
from dataclasses import dataclass
import math

import numpy as np

from temsim.physics.beam_statistics import TransverseBeamStatistics, transverse_beam_statistics


@dataclass(frozen=True)
class SurfaceFocusMeasurement:
    surface_z_mm: float
    statistics: TransverseBeamStatistics
    local_waist_offset_nm: float
    variance_second_derivative: float
    upstream_rms_radii_m: tuple[float, float, float]
    step_mm: float
    effective_rays: float | None = None
    source_population_identity: str | None = None
    surviving_source_ids: tuple[int, ...] | None = None
    transmitted_source_weight: float | None = None
    column_prefix_reused: bool = False


def surface_z_mm(state) -> float:
    z=float(state.sample.z_mm)
    thickness=float(state.sample.thickness_nm)
    if not math.isfinite(z) or not math.isfinite(thickness) or thickness<0:
        raise ValueError('Surface focus requires finite sample Z and non-negative thickness')
    return z-thickness*.5e-6


def local_waist_from_radii(radii_m, spacing_m: float) -> tuple[float,float]:
    """One-sided variance derivative at the last of three upstream planes.

Returns (estimated local waist offset in nm, variance second derivative).
A positive second derivative distinguishes a local minimum from a maximum.
No field-free extrapolation across the specimen is needed.
"""
    r=np.asarray(radii_m,dtype=float)
    h=float(spacing_m)
    if r.shape!=(3,) or not np.all(np.isfinite(r)) or np.any(r<0) or not math.isfinite(h) or h<=0:
        raise ValueError('Focus derivative requires three finite radii and positive plane spacing')
    v=r*r
    # Difference before combining to reduce subtraction of the common radius.
    d0,d1=v[2]-v[1],v[1]-v[0]
    first=(3*d0-d1)/(2*h)
    second=(d0-d1)/(h*h)
    offset=-first/second*1e9 if second>0 else math.nan
    return float(offset),float(second)


class UnifiedSurfaceFocusEvaluator:
    """Read-only surface observations with exact source and proved prefix reuse.

    Only the declared round-lens excitation percentages may differ between
    trials. No preset, scan calibration, legacy kick or field cutoff is used.
    Gun reuse uses the production dependency signature; column reuse uses the
    production swept-domain, numerical-grid and full-state checkpoint proof.
    """

    def __init__(self, state, *, controls=(), step_mm=.05, upstream_spacing_nm=100.):
        from temsim.instrument_snapshot import capture_instrument_snapshot
        from temsim.simulation_modes import is_unified
        if not is_unified(state):
            raise ValueError("Unified surface evaluation requires Finite-Field Optics")
        if state.electron_gun.source_representation != "classical_particles" or state.vacuum_map.enabled:
            raise ValueError("Unified surface evaluation requires classical particles without residual-medium transport")
        self.controls = tuple(controls)
        lenses = {lens.key: lens for lens in state.lenses}
        if (len(self.controls) != len(set(self.controls)) or any(
                key not in lenses or not lenses[key].enabled or lenses[key].z_mm > state.sample.z_mm
                for key in self.controls)):
            raise ValueError("Surface controls must be distinct installed pre-sample lenses")
        self.step_mm, self.spacing_nm = float(step_mm), float(upstream_spacing_nm)
        if not math.isfinite(self.step_mm) or self.step_mm <= 0 or not math.isfinite(self.spacing_nm) or self.spacing_nm <= 0:
            raise ValueError("Surface step and plane spacing must be positive and finite")
        self._snapshot = capture_instrument_snapshot(state)
        self._initial = {key: float(lenses[key].percent) for key in self.controls}
        self._gun = self._gun_signature = self._segment = None
        self._sources = {}

    def measure(self, state):
        from temsim.instrument_snapshot import capture_instrument_snapshot
        from temsim.physics.beam_current import effective_source_current_a
        from temsim.physics.particle_sections import _trace_segment, _events, _digest_arrays, gun_dependency_signature
        from temsim.physics.ray_identity import emitted_source_identity
        from temsim.physics.simulation import _validate_gun_flight_times
        from temsim.optics.electron_gun.source import trace_source_to_exit
        from temsim.physics.optical_tuning import check_tuning_cancelled

        check_tuning_cancelled(state)
        original = capture_instrument_snapshot(state)
        candidate = original.restore()
        if callable(getattr(state, "_tuning_cancelled", None)):
            candidate._tuning_cancelled = state._tuning_cancelled
        lenses = {lens.key: lens for lens in candidate.lenses}
        values = {}
        for key in self.controls:
            value = float(lenses[key].percent)
            if not math.isfinite(value) or not 0 <= value <= lenses[key].max_percent:
                raise ValueError("Surface trial excitation is outside the configured bounds")
            values[key] = value
            lenses[key].percent = self._initial[key]
        if capture_instrument_snapshot(candidate).digest != self._snapshot.digest:
            raise ValueError("Surface trial changed inputs outside the declared excitation controls")
        for key, value in values.items():
            lenses[key].percent = value
        if effective_source_current_a(candidate) <= 0:
            raise ValueError("Surface focus requires a nonzero physical source current")
        candidate.step_mm = min(float(candidate.step_mm), self.step_mm)
        start = float(candidate.electron_gun.exit_plane_z_mm)
        end, spacing = surface_z_mm(candidate), self.spacing_nm * 1e-6
        if not math.isfinite(candidate.step_mm) or candidate.step_mm <= 0 or end - 2 * spacing <= start:
            raise ValueError("Surface observation planes must follow the physical gun exit")
        planes = (end - 2 * spacing, end - spacing, end)
        signature = gun_dependency_signature(candidate)
        if self._gun is None or not signature or signature != self._gun_signature:
            self._gun = self._sources.get(signature) if signature else None
            if self._gun is None:
                self._gun = trace_source_to_exit(candidate)
            if not _validate_gun_flight_times(self._gun):
                self._gun = None
                raise ValueError("Unified surface focus requires the executed gun flight-time history")
            if signature:
                # Trial fields can change the exact gun dependency identity.
                # Bound retained gun history instead of accumulating every fit.
                self._sources.clear()
                self._sources[signature] = self._gun
            self._gun_signature = signature
            self._segment = None
        gun, emitted = self._gun, self._gun.exit_bundle
        identity = emitted_source_identity(gun)
        initial = tuple(np.asarray(getattr(emitted, name)) for name in
                        ("x_m", "tx_rad", "y_m", "ty_rad", "flight_time_s"))
        offsets, weights = np.asarray(emitted.energy_offset_ev), np.asarray(emitted.weight)
        kinetic = float(candidate.electron_gun.nominal_exit_energy_ev) + offsets
        survival = (np.asarray(emitted.alive, bool), np.asarray(gun.blocked_z_mm), list(gun.blocked_key))
        segment, _resume, reused = _trace_segment(candidate, "incident", start, end,
            initial, offsets, weights, identity, survival, _events(candidate), self._segment, math.inf,
            initial_kicks=True, save_z_mm=planes, initial_kinetic_energy_ev=kinetic)
        self._segment = segment
        alive = np.asarray(segment.branch.alive, bool) & (weights > 0)
        checkpoints = segment.checkpoints
        rows = []
        for plane in planes:
            indices = np.flatnonzero(np.abs(checkpoints.z_mm - plane) < 1e-10)
            if len(indices) != 1:
                raise ValueError("Missing exact unified surface-focus checkpoint")
            row = int(indices[0])
            values = tuple(getattr(checkpoints, key)[row] for key in ("x_m", "y_m", "tx_rad", "ty_rad"))
            if any(not np.all(np.isfinite(value[alive])) for value in values):
                raise ValueError("Nonfinite transmitted unified surface-focus trajectory")
            rows.append(transverse_beam_statistics(*values, alive=alive, weights=weights))
        radii = tuple(row.radius_rms_m for row in rows)
        offset, second = local_waist_from_radii(radii, spacing * 1e-3)
        transmitted = weights[alive]
        effective = float(transmitted.sum()**2 / (transmitted @ transmitted)) if np.any(transmitted) else 0.
        population = _digest_arrays(*initial, kinetic, weights, survival[0], survival[1], identity[0])
        known = np.asarray(identity[0])
        surviving_ids = (tuple(map(int, known[alive])) if np.all(known >= 0)
                         and len(np.unique(known)) == len(known) else None)
        if capture_instrument_snapshot(state).digest != original.digest:
            raise ValueError("Live inputs changed during unified surface measurement")
        return SurfaceFocusMeasurement(end, rows[-1], offset, second, radii, candidate.step_mm, effective,
            population, surviving_ids, float(transmitted.sum()), bool(reused))
