"""Statistical wave reconstruction from an installed Large Angle specimen trace.

The model needs a single-valued mapping from the round incident beam at
860 mm to the canonical specimen pupil. The image of that disk can be very
noncircular. Fit the phase on the incident disk to avoid extrapolating its
gradient into the empty sectors of a circular output pupil.
"""
from __future__ import annotations

import numpy as np
from numpy.polynomial import polynomial as poly
from scipy import ndimage
from scipy.constants import e, h
from scipy.spatial import cKDTree

from temsim.fem.diffraction import (
    _angles, _angular_distribution, _axes, _deposit, _groups, _spot, _translate,
    _wave, wavelength_nm,
)

# The high-statistics mapped-pupil comparison resolves additional energy
# bands. General FEM diffraction and the search solver retain their limits.
MAX_ENERGY_BINS = 128


def _powers(order):
    return [(j, n-j) for n in range(order+1) for j in range(n+1)]


def _basis(points, powers):
    x, y = points.T
    return np.column_stack([x**i*y**j for i, j in powers])


def _polynomial(coefficients, powers):
    order = max(sum(pair) for pair in powers)
    result = np.zeros((order+1, order+1, *coefficients.shape[1:]))
    result[tuple(np.array(powers).T)] = coefficients
    return result


def _value(coeff, uv):
    return poly.polyval2d(*uv.T, coeff).T


def _jacobian(coeff, uv):
    return np.stack([_value(poly.polyder(coeff, axis=i), uv) for i in range(2)], axis=-1)


def _fit_map(uv, states, energy, w, order, chromatic_order):
    """Joint fit to position and canonical frequency with energy-dependent terms."""
    powers = _powers(order)
    basis = _basis(uv, powers)
    terms = len(_powers(chromatic_order))
    full = np.column_stack((basis, basis[:, :terms]*energy[:, None]))
    if np.ptp(energy) < 1.e-9:
        full = basis
    if len(uv) < full.shape[1]*2:
        raise ValueError("Too few arrivals to estimate the specimen pupil")
    scale = np.sqrt(w[:, None])
    coefficients, _, rank, s = np.linalg.lstsq(full*scale, states*scale, rcond=1.e-11)
    if rank != full.shape[1] or s[0]/s[-1] > 1.e8:
        raise ValueError("Incident angular or energy coverage is insufficient for this fit")
    ordinary = coefficients[:len(powers)]
    slope = np.zeros_like(ordinary)
    if len(coefficients) > len(powers):
        slope[:terms] = coefficients[len(powers):]
    return (_polynomial(ordinary, powers), _polynomial(slope, powers),
            full @ coefficients, float(s[0]/s[-1]))


def _disk():
    """Area quadrature for deterministic phase integration, with a boundary guard."""
    r, w = np.polynomial.legendre.leggauss(18)
    radii = np.sqrt((r+1.)/2.)
    theta = 2*np.pi*np.arange(64)/64.
    grid = (radii[:, None]*np.exp(1j*theta)).ravel()
    return np.column_stack((grid.real, grid.imag)), np.repeat(w/128., 64)


def _boundary(qmap, disk):
    """Reject folds and overlapping pupil branches before any Fourier transform."""
    theta = 2*np.pi*np.arange(2049)/2048.
    border = np.column_stack((np.cos(theta), np.sin(theta)))
    directions = _value(qmap, border)
    det = np.linalg.det(_jacobian(qmap, np.vstack([disk, border, [0., 0.]])))
    if not np.isfinite(det).all() or det.min() <= det.max()*1.e-6 or det.max() <= 0.:
        raise ValueError("Folded or singular specimen pupil. A single phase cannot represent the branches")
    center = qmap[0, 0]
    delta = directions-center
    angle = np.unwrap(np.arctan2(delta[:, 1], delta[:, 0]))
    if np.any(np.diff(angle) <= 0.) or not np.isclose(angle[-1]-angle[0], 2*np.pi):
        raise ValueError("Specimen pupil is not a simple star-shaped image of the incident disk")
    return center, angle, np.linalg.norm(delta, axis=1), det


def _grid(qmap, q, disk):
    center, angle, edge, det = _boundary(qmap, disk)
    # The measured pupil has three long lobes. Never fill the intervening gaps.
    if np.max(abs(center))+edge.max() >= q[-1]:
        raise ValueError("Specimen pupil exceeds the sampled Fourier grid. Reduce the pitch")
    use = np.flatnonzero(abs(q) <= np.max(abs(center))+edge.max())
    x, y = np.meshgrid(q[use]-center[0], q[use]-center[1])
    direction = (np.arctan2(y, x)-angle[0]) % (2*np.pi)+angle[0]
    active = np.hypot(x, y) <= np.interp(direction, angle, edge)
    iy, ix = (use[i] for i in np.nonzero(active))
    target = np.column_stack((q[ix], q[iy]))
    if len(target) < 100:
        raise ValueError("Insufficient Fourier samples. Increase the field of view")
    # Initial nearest-node estimate followed by Newton inversion of the actual map.
    ids = cKDTree(_value(qmap, disk)).query(target)[1]
    uv = disk[ids].copy()
    for _ in range(6):
        error = _value(qmap, uv)-target
        if abs(error).max() < 1.e-9:
            break
        uv -= np.linalg.solve(_jacobian(qmap, uv), error[..., None])[..., 0]
    jac = np.linalg.det(_jacobian(qmap, uv))
    if (not np.isfinite(uv).all() or np.max(abs(_value(qmap, uv)-target)) > 1.e-6
            or np.max(np.linalg.norm(uv, axis=1)) > 1.001 or np.min(jac) <= 0.):
        raise ValueError("Unable to invert the specimen pupil without overlapping branches")
    return (iy, ix), uv, jac, dict(
        min_jacobian=float(det.min()), max_jacobian=float(det.max()),
        min_edge_inv_nm=float(edge.min()), max_edge_inv_nm=float(edge.max()),
        active_cells=len(jac), folded=False,
    )


def _phase(qmap, xmap, disk, quadrature, order):
    """Stationary image x = grad_q S. S is in cycles and q in cycles/nm."""
    powers = _powers(order)[1:]
    x, y = disk.T
    gradient = np.stack([np.column_stack((i*x**max(i-1, 0)*y**j,
                                         j*x**i*y**max(j-1, 0))) for i, j in powers], axis=-1)
    # J^T grad_q S = grad_uv S. Minimize the residual in real-space nm.
    jac = _jacobian(qmap, disk)
    model = np.linalg.solve(jac.swapaxes(1, 2), gradient)
    target = _value(xmap, disk)
    scale = np.sqrt(quadrature[:, None])
    coeff, _, rank, s = np.linalg.lstsq((model*scale[..., None]).reshape(-1, len(powers)),
                                        (target*scale).ravel(), rcond=1.e-11)
    if rank != len(powers) or s[0]/s[-1] > 1.e8:
        raise ValueError("Phase gradient is ill-conditioned on the mapped pupil")
    error = target-model @ coeff
    return _polynomial(coeff, powers), float(np.sqrt(quadrature @ np.sum(error**2, axis=1)))


def _density(uv, weights, points, scale):
    """Estimate angular current before distortion, then push forward by 1/det J."""
    axis = np.linspace(-1.25, 1.25, 321)
    sigma = max(.015, scale*.38*(weights @ weights)**(1./6.))
    mask = np.hypot(axis, axis[:, None]) <= 1.
    step = axis[1]-axis[0]
    hist = _deposit((uv-axis[0])/step, weights, len(axis))
    density = ndimage.gaussian_filter(hist, sigma/step, mode="constant")
    fraction = ndimage.gaussian_filter(mask.astype(float), sigma/step, mode="constant")
    return ndimage.map_coordinates(density/np.maximum(fraction, 1.e-12),
                                    ((points-axis[0])/step).T[::-1], order=1)


def halo_metrics(x_nm, image, centroid_xy_nm):
    """Fixed physical cuts around the current centroid, shared across all fits.

    A split core has no unique first minimum. Measure current and peak leakage
    beyond the same two radii. Sum third harmonic magnitudes ring by ring so
    different orientations in successive annuli cannot cancel each other.
    """
    cx, cy = centroid_xy_nm
    z = (x_nm-cx)[None, :]+1j*(x_nm-cy)[:, None]
    radius = abs(z)
    power = image/image.sum()
    bins = np.floor(radius/.025).astype(int)
    coeff = power*np.exp(3j*np.angle(z))
    # A pixel at the exact center has no preferred azimuth.
    coeff[radius == 0.] = 0.
    real = np.bincount(bins.ravel(), coeff.real.ravel())
    imag = np.bincount(bins.ravel(), coeff.imag.ravel())
    outer = radius > .25
    return dict(outside_05_fraction=float(power[outer].sum()),
                outside_10_fraction=float(power[radius > .5].sum()),
                outside_05_peak_ratio=float(np.max(power[outer], initial=0.)/power.max()),
                third_harmonic_fraction=float(np.hypot(real, imag).sum()))


def _stationary_positions(phase, qmap, uv):
    """Transform the fitted phase gradient on the incident disk into specimen nm."""
    gradient = _jacobian(phase, uv)
    jac = _jacobian(qmap, uv)
    return np.linalg.solve(jac.swapaxes(-1, -2), gradient[..., None])[..., 0]


def reconstruct(rays, *, pixels=1024, pitch_nm=.006, energy_bins=7, map_order=9,
                phase_order=12, chromatic_order=3, smoothing_scale=1., include_residuals=True,
                phase_spread=False, mode_callback=None):
    """Return JSON-ready metrics and [y, x] intensity in absolute µA per cell.

    Required arrays are end, entrance (each x, y in m and two slopes),
    current_uA, energy_eV and scalar axial_field_T. The modeled source is
    incoherent across energy channels. Within a channel, propagate one
    coherent pupil and apply only the intercept residual about that channel's
    conditional expectation. This retains within-bin spread without adding
    a second source convolution or chromatic envelope. Comparisons with the
    full 3-D FEM trace must use the same physical specimen plane. For a
    sensitivity check, phase_spread uses the residual about the fitted
    scalar phase gradient, treating non-integrable shifts as incoherent.
    mode_callback(pupil, diagnostics, offsets, weights) receives the complex
    pupil in sqrt(uA) and conditional translations in nm for specimen transport.
    """
    if phase_spread and not include_residuals:
        raise ValueError("Phase spread requires the residual translation kernel")
    if (type(map_order) is not int or not 1 <= map_order <= 12
            or type(phase_order) is not int or not 2 <= phase_order <= 16
            or type(chromatic_order) is not int or not 0 <= chromatic_order <= map_order
            or type(include_residuals) is not bool or not .1 <= smoothing_scale <= 3.):
        raise ValueError("Invalid map or phase order, residual setting or smoothing scale")
    x, q = _axes(pixels, pitch_nm)
    end = np.asarray(rays["end"], float)
    entrance = np.asarray(rays["entrance"], float)
    current = np.asarray(rays["current_uA"], float)
    energy = np.asarray(rays["energy_eV"], float)
    bz = float(rays["axial_field_T"])
    if (end.shape != (current.size, 4) or entrance.shape != end.shape
            or current.ndim != 1 or energy.shape != current.shape or not len(current)
            or any(not np.isfinite(v).all() for v in (current, end, entrance, energy, bz))
            or np.min(current) <= 0. or np.min(energy) <= 0.):
        raise ValueError("Require finite paired arrival and entrance states with positive current and energy")
    w = current/current.sum()
    uv = entrance[:, 2:]-w @ entrance[:, 2:]
    # Antipodal launch pairs preserve the centered axis. Use the full observed
    # extent of the incident slopes, never the requested angular percentile.
    radius = float(np.max(np.linalg.norm(uv, axis=1)))
    if radius <= 0.:
        raise ValueError("Incident slopes do not span a pupil")
    uv /= radius
    origin = w @ end[:, :2]
    positions = (end[:, :2]-origin)*1.e9
    slope = end[:, 2:]
    directions = slope/np.sqrt(1.+np.sum(slope**2, axis=1))[:, None]
    # Canonical wave vector in the local symmetric gauge. Electron charge is -e.
    shift = (-.5e-9*e/h*bz)*np.column_stack((-end[:, 1], end[:, 0]))
    mean = float(w @ energy)
    de = energy-mean
    sigma = float(np.sqrt(w @ de**2))
    wavelength = wavelength_nm(mean)
    # The wavelength is restored per channel, so the magnetic shift scales only once.
    states = np.column_stack((directions/wavelength+shift, positions))
    base, response, predicted, condition = _fit_map(uv, states, de, w, map_order, chromatic_order)
    residual = positions-predicted[:, 2:]
    source_rms = float(np.sqrt(w @ np.sum(residual**2, axis=1)))
    labels = _groups(energy, current, None, energy_bins, max_bins=MAX_ENERGY_BINS)
    disk, quadrature = _disk()
    intensity = np.zeros((pixels, pixels))
    channels, modes, warnings = [], [], []
    for label in np.unique(labels):
        ids = labels == label
        mass = float(current[ids].sum())
        wi = current[ids]/mass
        center_energy = float(wi @ energy[ids])
        dl = center_energy-mean
        lam = wavelength_nm(center_energy)
        mapping = base+dl*response
        xmap = mapping[..., 2:]
        # Convert the mean-energy canonical fit back to mechanical directions
        # before applying this channel's wavelength and the local vector potential.
        local_shift = (-.5e-18*e/h*bz)*np.stack((-xmap[..., 1], xmap[..., 0]), axis=-1)
        local_shift[0, 0] += (-.5e-9*e/h*bz)*np.array([-origin[1], origin[0]])
        qmap = (mapping[..., :2]-local_shift)*(wavelength/lam)+local_shift
        grid, points, jac, diagnostics = _grid(qmap, q, disk)
        phase, phase_rms = _phase(qmap, xmap, disk, quadrature, phase_order)
        unwrapped = np.full_like(intensity, np.nan)
        unwrapped[grid] = -2*np.pi*_value(phase, points)
        max_step = max(float(np.nanmax(abs(np.diff(unwrapped, axis=k)))) for k in (0, 1))
        density = _density(uv[ids], wi, points, smoothing_scale)/jac
        density *= mass/density.sum()
        pupil = np.zeros_like(intensity, complex)
        pupil[grid] = np.sqrt(density)*np.exp(1.j*unwrapped[grid])
        image = abs(_wave(pupil))**2
        # The unresolved variation at fixed entrance angle includes source
        # size and within-bin chromatic spread. Never reuse raw landing offsets.
        reference = (_stationary_positions(phase, qmap, uv[ids]) if phase_spread
                     else _value(xmap, uv[ids]))
        offsets = positions[ids]-reference
        if include_residuals:
            if abs(offsets).max() >= .5*pixels*pitch_nm:
                raise ValueError("Residual offsets exceed the periodic cell. Increase the field of view")
            image = _translate(image, offsets, wi, pitch_nm)
        intensity += image
        channels.append(_angular_distribution(q, abs(pupil)**2, lam))
        modes.append(dict(mode_id=int(label), energy_eV=center_energy, current_uA=mass,
                          effective_rays=float(1./(wi @ wi)), wavelength_nm=lam,
                          phase_residual_rms_nm=phase_rms, max_phase_step_rad=max_step,
                          translation_rms_nm=float(np.sqrt(wi @ np.sum(offsets**2, axis=1))),
                          **diagnostics))
        if mode_callback is not None:
            mode_callback(pupil, modes[-1], offsets, wi)
    if not np.isclose(intensity.sum(), current.sum(), rtol=1.e-10, atol=0.):
        raise ArithmeticError("Propagation changed the accepted current")
    spot = _spot(x, intensity)
    spot.update(halo_metrics(x, intensity, spot["centroid_xy_nm"]))
    angles = _angles(channels)
    if max(m["max_phase_step_rad"] for m in modes) >= .9*np.pi:
        warnings.append("Phase steps exceed the sampling margin. Increase the field of view.")
    if max(m["max_edge_inv_nm"] for m in modes) >= .25/pitch_nm:
        warnings.append("Intensity bandwidth approaches Nyquist. Reduce the pitch.")
    if min(m["effective_rays"] for m in modes) < 100:
        warnings.append("Sparse angular sampling within an energy channel.")
    if spot["boundary_fraction"] > .005:
        warnings.append("More than 0.5% of the power reaches the outer grid strip.")
    if spot["fwhm_nm"] is None or spot["fwhm_nm"] < 3.*pitch_nm:
        warnings.append("Dominant peak is unresolved.")
    if ndimage.label(intensity >= .5*intensity.max(), structure=np.ones((3, 3)))[1] > 1:
        warnings.append("Multiple half-height lobes. FWHM describes only the dominant peak.")
    if max(m["phase_residual_rms_nm"] for m in modes) > .2*spot["d50_nm"]:
        warnings.append("Phase-gradient mismatch is appreciable relative to D50.")
    return dict(schema="large-angle-mapped-pupil-v1", pixels=pixels, pitch_nm=pitch_nm,
                rays=len(w), modes=len(modes), map_order=map_order, phase_order=phase_order,
                chromatic_order=chromatic_order, smoothing_scale=smoothing_scale,
                include_residuals=include_residuals, sample_pA=float(intensity.sum()*1.e6),
                energy_eV=mean, energy_sigma_eV=sigma, axial_field_T=bz,
                origin_xy_nm=(origin*1.e9).tolist(), incident_slope_radius=radius,
                map_condition=condition, residual_rms_nm=source_rms,
                max_phase_step_rad=max(m["max_phase_step_rad"] for m in modes),
                min_jacobian=min(m["min_jacobian"] for m in modes), folded=False,
                phase_residual_rms_nm=float(np.sqrt(sum(m["current_uA"]*m["phase_residual_rms_nm"]**2
                                                        for m in modes)/current.sum())),
                mode_diagnostics=modes, warnings=warnings,
                model="Single mapped incident disk. Local symmetric Bz gauge. Energy modes are incoherent. "
                      "The empirical support and residual translations are model assumptions.",
                  **({"phase_spread": True} if phase_spread else {}), **spot, **angles), intensity
