"""Explicit development solve of a planar tip's driven near field.

This is a Robin reservoir at the *physical tip*, not a downstream source.
The stationary scalar, spinless Klein--Gordon orbital equation retains both
axial directions and evanescent transverse channels. The reservoir has the
same normal admittance k(E) for all modes of one energy: their occupation
weights are not changed by separate transmitted-current normalisation.

The adapter captures the actual instrument electric field. It accepts only a
bounded electrostatic domain whose box fits inside all hardware and contains
no magnetic operator. Its far face has an explicit local outgoing load. That
is a DEVELOPMENT termination, not a solved load from the remainder of the gun;
this result cannot be admitted as a TipGunCheckpoint or full-chain result.
"""
from dataclasses import dataclass
import math

import numpy as np
from scipy.constants import c, e, hbar, m_e
from scipy.linalg import solve

from temsim.immutable_json import freeze_json


@dataclass(frozen=True)
class PlanarTipBoundaryNumerics:
    end_z_nm: float = 2.
    axial_slices: int = 4
    spectral_pixels: int = 24
    potential_quadrature_factor: int = 2
    source_spectral_tail_tolerance: float = 1e-6
    maximum_working_bytes: int = 2*1024**3

    def validate(self):
        if not math.isfinite(self.end_z_nm) or self.end_z_nm <= 0:
            raise ValueError("Near-tip endpoint must be positive and finite in nm")
        for name, lower, upper in (("axial_slices", 1, 4096),
                                   ("spectral_pixels", 2, 64),
                                   ("potential_quadrature_factor", 2, 16)):
            value = getattr(self, name)
            if type(value) is not int or not lower <= value <= upper:
                raise ValueError(f"{name} must be an integer in [{lower}, {upper}]")
        if not math.isfinite(self.source_spectral_tail_tolerance) or not 0 < self.source_spectral_tail_tolerance < 1:
            raise ValueError("Source spectral tail tolerance must lie in (0, 1)")
        if type(self.maximum_working_bytes) is not int or self.maximum_working_bytes <= 0:
            raise ValueError("Near-tip memory budget must be a positive integer")
        return self


def _frozen(array):
    value = np.asarray(array)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


@dataclass(frozen=True)
class DrivenBoundarySolution:
    """Complex traces and covariant normal derivatives, in the same chart.

    Coefficients use unit incident current in inverse-length chart units:
    Im(f* Df) is a fraction of incident current. Multiplication by hbar/m
    cancels between numerator and denominator. This is never an L2 flux rule.
    """
    amplitude: np.ndarray
    derivative_per_m: np.ndarray
    injected_amplitude: np.ndarray
    reflected_amplitude: np.ndarray
    current_fraction: np.ndarray
    record: object

    def __post_init__(self):
        for name in ("amplitude", "derivative_per_m", "injected_amplitude",
                     "reflected_amplitude", "current_fraction"):
            object.__setattr__(self, name, _frozen(getattr(self, name)))
        object.__setattr__(self, "record", freeze_json(self.record))


def solve_robin_load(load, boundary_coefficients, normal_wave_number_per_m):
    """Couple an unchanged reservoir shape to a COMPLETE supplied right load.

    At the left face Df + i*k_n*f = 2*i*k_n*a. ``boundary_coefficients``
    retains its input L2 norm; no omitted support or physical loss is restored.
    k_n is the physical injection admittance, independent of the load's
    numerical current chart kappa. Both directions are solved simultaneously.
    """
    shape = np.asarray(boundary_coefficients, complex)
    k = normal_wave_number_per_m
    if (shape.ndim != 1 or not np.isfinite(shape).all()
            or not math.isfinite(k) or k <= 0
            or load.input_admittance.shape != (len(shape), len(shape))):
        raise ValueError("Finite reservoir coefficients and positive normal admittance are required")
    incident = shape/math.sqrt(k)
    total = solve(load.input_admittance+1j*k*np.eye(len(shape)), 2j*k*incident,
                  check_finite=False)
    amplitude, derivative = load.propagate(total)
    reflected = total-incident
    injected = float(k*np.vdot(incident, incident).real)
    returned = float(k*np.vdot(reflected, reflected).real)
    current = np.imag(np.sum(amplitude.conj()*derivative, axis=1))
    imbalance = float(abs(injected-returned-current[-1]))
    drift = float(np.max(abs(current-current[0])))
    tolerance = 1e-8*max(injected, 1e-30)
    if (not np.isfinite(current).all() or current.min() < -tolerance
            or imbalance > tolerance or drift > tolerance):
        raise ValueError("Driven boundary did not conserve incident, reflected and transmitted current")
    return DrivenBoundarySolution(amplitude, derivative, incident, reflected, current, {
        "injected_current_fraction": injected, "reflected_current_fraction": returned,
        "transmitted_current_fraction": float(current[-1]),
        "current_balance_residual": imbalance, "interior_current_residual": drift,
        "reservoir_normal_wave_number_per_m": float(k),
        "normalisation": "common normal-admittance flux per energy; no output normalisation",
    })


def _wave_number_squared(energy_ev):
    kinetic = np.asarray(energy_ev)
    return 2*m_e*e/hbar**2*kinetic*(1+kinetic/(2*m_e*c*c/e))


def _retained_source(mode, pixels, tolerance):
    from temsim.optics.electron_gun.tip_coherence import wavelength_m
    plane = mode.plane
    full = plane.full_amplitude(float(wavelength_m(mode.energy_kev*1e3)))
    if pixels > min(full.shape):
        raise ValueError("Retained source channels exceed the emitted source grid")
    spectrum = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(full), norm="ortho"))
    slices = tuple(slice(n//2-pixels//2, n//2-pixels//2+pixels) for n in full.shape)
    retained = spectrum[slices]
    missing = max(0., float(np.sum(abs(spectrum)**2)-np.sum(abs(retained)**2)))
    if missing > tolerance:
        raise ValueError(f"Near-tip source spectral support is unresolved ({missing:.6g}); increase spectral_pixels")
    # This changes the sampling pitch, never the physical transverse period.
    basis = plane.basis_m @ np.diag((full.shape[1]/pixels, full.shape[0]/pixels))
    return retained.ravel(), basis, missing


def _guard_hardware(state, stop_mm, corner_radius_mm):
    from temsim.physics.column_wave import _component_events, _wave_apertures, _wave_bores, _expanded_profile_axis
    from temsim.physics.core import capture_gun_source_support
    gun = state.electron_gun
    if stop_mm >= gun.exit_plane_z_mm:
        raise ValueError("The local boundary termination is not a full gun-exit load")
    if bool(getattr(state, "energy_filter_installed", False)) and state.energy_filter.entrance_z_mm <= stop_mm:
        raise ValueError("The local tip domain reaches the energy filter; it cannot be bypassed")
    support = capture_gun_source_support(state, 0., stop_mm, maximum_step_mm=stop_mm/8)
    # Hardware inspection does not admit or execute a downstream column model.
    # In particular, an unsupported device below the gun cannot become a
    # prerequisite for resolving the physical local emission boundary.
    walls, placed_bores = _wave_bores(state, 0., stop_mm)
    _, _, radii = _expanded_profile_axis(np.asarray(support.z_mm), walls)
    _, owners = _component_events(state, 0., stop_mm)
    if (_wave_apertures(state, 0., stop_mm) or placed_bores
            or owners or np.any(radii <= corner_radius_mm)):
        raise ValueError("An installed column interception/field requires a joint near-tip operator")
    for part in gun.bore_components:
        low = part.mechanical_center_from_tip_mm-.5*part.mechanical_length_mm
        high = part.mechanical_center_from_tip_mm+.5*part.mechanical_length_mm
        if high >= 0 and low <= stop_mm and corner_radius_mm >= .5*part.mechanical_clear_bore_diameter_mm:
            raise ValueError(f"Near-tip box intersects {part.key}; its absorption cannot be omitted")
    for aperture in (gun.dpa_aperture, gun.c1_aperture):
        if bool(aperture.enabled) and 0 <= aperture.z_mm <= stop_mm:
            raise ValueError(f"Near-tip domain reaches {aperture.key}; its mask cannot be omitted")
    return support.signature
