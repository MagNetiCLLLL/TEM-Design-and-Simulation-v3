"""CPU pupil reconstruction at one FEM specimen plane.

This is a statistical wave model. Ray intensities do not uniquely specify a
mutual intensity. Each energy/source group has one fitted coherent pupil.
Only its unexplained geometric spread enters the optional translation mixture.
See docs/nanoprobe/fem_diffraction.md for conventions and diagnostics.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy import fft, ndimage
from scipy.constants import c, e, h, m_e

from temsim.physics.beam_statistics import _weighted_quantile


@dataclass(frozen=True)
class ProbeResult:
    """Centered axes, arrays indexed [y,x]. Power is µA per cell in either plane."""

    x_nm: np.ndarray
    q_inv_nm: np.ndarray
    intensity: np.ndarray
    far_field: np.ndarray
    representative_amplitude: np.ndarray
    representative_pupil: np.ndarray
    metrics: dict

    @property
    def amplitude(self):
        """Single coherent component before residual blur, if unambiguous."""
        return self.representative_amplitude if self.metrics["modes"] == 1 else None


def wavelength_nm(energy_eV):
    """Relativistic de Broglie wavelength for a kinetic energy in eV."""
    if not np.isfinite(energy_eV) or energy_eV <= 0:
        raise ValueError("Positive finite kinetic energy in eV required")
    return float(1e9 * h * c / e / math.sqrt(energy_eV * (energy_eV + 2*m_e*c*c/e)))


def _axes(pixels, pitch_nm):
    if (type(pixels) is not int or not 32 <= pixels <= 4096
            or not np.isfinite(pitch_nm) or pitch_nm <= 0):
        raise ValueError("Use a square grid of 32–4096 pixels and a positive pitch in nm")
    return (np.arange(pixels) - pixels//2) * pitch_nm, fft.fftshift(fft.fftfreq(pixels, pitch_nm))


def _wave(pupil):
    return fft.fftshift(fft.ifft2(fft.ifftshift(pupil), norm="ortho", workers=1))


def _angular_distribution(q, power, wavelength):
    """Sparse direction cosines for a single channel. Keep the carrier tilt."""
    iy, ix = np.nonzero(power)
    x, y = q[ix] * wavelength, q[iy] * wavelength
    s = x*x + y*y
    if np.any(s >= 1.):
        raise ValueError("Pupil contains non-forward frequencies")
    return np.column_stack((x, y, np.sqrt(1.-s))), power[iy, ix]


def _angles(channels):
    directions, current = map(np.concatenate, zip(*channels))
    axis = np.average(directions, axis=0, weights=current)
    axis /= np.linalg.norm(axis)
    a = 1e3 * np.arctan2(np.linalg.norm(np.cross(directions, axis), axis=1), directions @ axis)
    return dict(alpha50_mrad=_weighted_quantile(a, current, .5),
                alpha95_mrad=_weighted_quantile(a, current, .95),
                alpha99_mrad=_weighted_quantile(a, current, .99),
                angular_axis_xyz=axis.tolist(), spectral_edge_mrad=float(a.max()))


def _widths(image, pitch):
    """Median first half-height chord through the dominant peak over 48 orientations."""
    row, col = np.unravel_index(np.argmax(image), image.shape)
    n = len(image)
    failure = dict(fwhm_nm=None, fwhm_min_nm=None, fwhm_max_nm=None,
                   fwhm_x_nm=None, fwhm_y_nm=None)
    limit = min(row, col, n-1-row, n-1-col)
    if limit < 2:
        return failure
    # Refine the maximum by a local parabola along each coordinate.
    def offset(left, center, right):
        divisor = 2*center - left - right
        return .5*(right-left)/divisor if divisor > 0 else 0.

    y = row + offset(*image[row-1:row+2, col])
    x = col + offset(*image[row, col-1:col+2])
    theta = np.arange(96) * (2*np.pi/96)
    s = np.arange(0., limit-.5, .125)
    lines = ndimage.map_coordinates(image, [y + np.sin(theta[:, None])*s,
                                            x + np.cos(theta[:, None])*s], order=3)
    level = lines[0, 0] * .5
    below = lines <= level
    if not np.all(below.any(axis=1)):
        return failure
    i = below.argmax(axis=1)
    j = np.arange(len(lines))
    left, right = lines[j, i-1], lines[j, i]
    radius = pitch * (s[i-1] + (level-left)/(right-left)*.125)
    widths = radius[:48] + radius[48:]
    return dict(fwhm_nm=float(np.median(widths)), fwhm_min_nm=float(widths.min()),
                fwhm_max_nm=float(widths.max()), fwhm_x_nm=float(widths[0]),
                fwhm_y_nm=float(widths[24]))


def _spot(x, image):
    """Current centroid and encircled diameters with split boundary pixels."""
    power = float(image.sum())
    cx, cy = (float(x @ image.sum(axis=k) / power) for k in (0, 1))
    dx, dy = x-cx, x-cy
    radius = np.hypot(dy[:, None], dx)
    pitch = x[1]-x[0]
    # Only a thin annulus can affect the containment crossing. Integrate
    # uniform pixel power over 8 x 8 subcells there to reduce staircase error.
    order = np.argsort(radius, axis=None)
    cdf = np.cumsum(image.ravel()[order])
    targets = power * np.array([.5, .8, .95])
    offsets = (np.arange(8)-3.5) * pitch/8
    diameters = {}
    for label, target, index in zip(("d50_nm", "d80_nm", "d95_nm"), targets,
                                    np.searchsorted(cdf, targets)):
        r = radius.flat[order[index]]
        inner = float(image[radius < r-1.5*pitch].sum())
        iy, ix = np.nonzero(abs(radius-r) <= 1.5*pitch)
        sub_r = np.hypot(dx[ix, None, None]+offsets, dy[iy, None, None]+offsets[:, None]).ravel()
        sub_w = np.repeat(image[iy, ix]/64., 64)
        sequence = np.argsort(sub_r)
        i = np.searchsorted(np.cumsum(sub_w[sequence]), target-inner)
        diameters[label] = float(2*sub_r[sequence[min(i, len(sequence)-1)]])
    row, col = np.unravel_index(np.argmax(image), image.shape)
    strip = max(1, len(image)//32)
    border = max(0., 1.-float(image[strip:-strip, strip:-strip].sum())/power)
    return dict(centroid_xy_nm=[cx, cy], peak_xy_nm=[float(x[col]), float(x[row])],
                boundary_fraction=border, **diameters, **_widths(image, pitch))


def _result(x, q, intensity, far, angular, representative, diagnostics, warnings, **extra):
    index, wave, pupil = representative
    current = float(far.sum())
    if not math.isclose(float(intensity.sum()), current, rel_tol=1e-11):
        raise ArithmeticError("Propagation changed the accepted current")
    pitch = float(x[1]-x[0])
    spot = _spot(x, intensity)
    if spot["boundary_fraction"] > .005:
        warnings.append("More than 0.5% of power reaches the outer grid strip. Increase the field of view.")
    if spot["fwhm_nm"] is None or spot["fwhm_nm"] < 3*pitch:
        warnings.append("The dominant peak has no resolved half-height width on this grid.")
    if ndimage.label(intensity >= .5*intensity.max(), structure=np.ones((3, 3)))[1] > 1:
        warnings.append("The half-height contour has multiple lobes. FWHM describes only the dominant peak.")
    if np.linalg.norm(np.subtract(spot["peak_xy_nm"], spot["centroid_xy_nm"])) > spot["d50_nm"]/2:
        warnings.append("The peak lies outside the central 50% power disk. Inspect the full profile.")
    if spot["d95_nm"] >= .9*len(x)*pitch:
        warnings.append("The 95% diameter approaches the periodic domain.")
    metrics = dict(schema="fem-pupil-diffraction-v1", sample_pA=current*1e6,
                   pixels=len(x), pitch_nm=pitch, modes=len(diagnostics),
                   representative_mode=index, representative_energy_eV=diagnostics[index]["energy_eV"],
                   mode_diagnostics=diagnostics, warnings=warnings, reliable=not warnings,
                   **spot, **_angles(angular), **extra)
    return ProbeResult(x, q, intensity, far, wave, pupil, metrics)


def coherent_probe(pupil, pitch_nm, energy_eV):
    """Transform an explicit centered complex pupil with |P|² in µA per bin."""
    values = np.asarray(pupil, dtype=complex)
    if values.ndim != 2 or values.shape[0] != values.shape[1] or not np.isfinite(values).all():
        raise ValueError("Supply a finite square complex pupil")
    x, q = _axes(len(values), pitch_nm)
    wavelength = wavelength_nm(energy_eV)
    far = abs(values)**2
    current = float(far.sum())
    if not 0 < current < math.inf:
        raise ValueError("Require finite positive total pupil power")
    directions, weights = _angular_distribution(q, far, wavelength)
    edge = float(1e3*np.arccos(np.min(directions[:, 2])))
    wave = _wave(values)
    warnings = []
    if np.max(np.ptp(directions[:, :2], axis=0)) / wavelength >= .5/pitch_nm:
        warnings.append("Intensity bandwidth may exceed Nyquist. Reduce the real-space pitch.")
    diagnostics = [dict(energy_eV=float(energy_eV), wavelength_nm=wavelength, current_uA=current)]
    return _result(x, q, abs(wave)**2, far, [(directions, weights)], (0, wave, values.copy()),
                   diagnostics, warnings, include_residuals=False, origin_xy_nm=[0., 0.],
                   sampled_edge_mrad=edge, pupil_edge_mrad=None,
                   edge_definition="Outer occupied pupil bin relative to the optical axis")


def _basis(uv, powers, gradient=False):
    """Cartesian scalar phase in dimensionless pupil coordinates, piston omitted."""
    x, y = uv.T
    if not gradient:
        return np.column_stack([x**i*y**j for i, j in powers])
    return np.stack([np.column_stack([i*x**max(i-1, 0)*y**j, j*x**i*y**max(j-1, 0)])
                     for i, j in powers], axis=-1)


def _fit_phase(uv, positions, weight, ids, order):
    powers = [(d-j, j) for d in range(1, order+1) for j in range(d+1)]
    gradient = _basis(uv, powers, gradient=True)
    a = gradient * np.sqrt(weight)[:, None, None]
    b = positions * np.sqrt(weight)[:, None]

    def solve(subset):
        coef, _, rank, s = np.linalg.lstsq(a[subset].reshape(-1, len(powers)),
                                          b[subset].ravel(), rcond=1e-11)
        if rank != len(powers) or s[0]/s[-1] > 1e8:
            raise ValueError("Angular samples cannot constrain the requested wave phase order")
        return coef, float(s[0]/s[-1])

    def rms(residual, w):
        return float(np.sqrt(np.average(np.sum(residual**2, axis=1), weights=w)))

    coef, condition = solve(slice(None))
    residual = positions - gradient @ coef
    # ID-stable split probes extrapolation. It does not provide an independent
    # field solve or independently sampled source population.
    holdout = np.random.default_rng(2718).permutation(np.argsort(ids))[:len(uv)//5]
    train = np.ones(len(uv), dtype=bool)
    train[holdout] = False
    try:
        check, _ = solve(train)
        held_out = rms(positions[holdout] - gradient[holdout] @ check, weight[holdout])
        # A slope-correlated rotational field cannot be the gradient of a
        # scalar pupil phase. Diagnose it with two unconstrained polynomials
        # of the same geometric degree on the same training split.
        vector = _basis(uv, [(0, 0)] + [p for p in powers if sum(p) < order])
        free, _, rank, _ = np.linalg.lstsq(vector[train]*np.sqrt(weight[train, None]), b[train], rcond=1e-11)
        vector_rms = (rms(positions[holdout]-vector[holdout] @ free, weight[holdout])
                      if rank == vector.shape[1] else None)
    except ValueError:
        held_out = vector_rms = None
    fit = dict(phase_order=order, condition=condition, scalar_powers_xy=[list(p) for p in powers],
               scalar_coefficients_nm=coef.tolist(), residual_rms_nm=rms(residual, weight),
               holdout_rms_nm=held_out, holdout_vector_rms_nm=vector_rms, holdout_count=len(holdout))
    return powers, coef, residual, fit


def _deposit(xy_bins, weight, pixels):
    """Positive, current-preserving linear interpolation onto cell centres."""
    indices = np.floor(xy_bins).astype(np.int64)
    fractions = xy_bins-indices
    out = np.zeros((pixels, pixels))
    for i in (0, 1):
        for j in (0, 1):
            factors = np.prod(1.-abs(fractions-[i, j]), axis=1)
            np.add.at(out, ((indices[:, 1]+j) % pixels, (indices[:, 0]+i) % pixels), weight*factors)
    return out


def _translate(image, residual, weight, pitch):
    """Average shifted intensities. Subpixel residuals use a finer translation mesh."""
    if np.max(abs(residual)) < pitch*1e-10:
        return image
    n = len(image)
    factor = 4 if n <= 512 else 2 if n <= 1024 else 1
    kernel = _deposit(residual * (factor/pitch), weight, n*factor)
    transfer = fft.rfft2(kernel, workers=1)
    indices = np.rint(fft.fftfreq(n)*n).astype(int)
    transfer = transfer[indices, :n//2+1]
    result = fft.irfft2(fft.rfft2(image, workers=1)*transfer, s=image.shape, workers=1)
    if result.min() < -1e-10*image.max():
        raise ValueError("Residual translation aliases the probe intensity. Use a smaller pitch.")
    return np.maximum(result, 0.)


def _groups(energies, current, mode_ids, energy_bins, *, max_bins=64):
    if type(energy_bins) is not int or not 1 <= energy_bins <= max_bins:
        raise ValueError(f"Select 1–{max_bins} energy bands")
    if mode_ids is not None:
        values = np.asarray(mode_ids)
        if (energy_bins != 1 or values.shape != current.shape or values.dtype.kind not in "iu"
                or len(np.unique(values)) > 64):
            raise ValueError("Specify integer mode IDs or energy bins separately")
        return values
    if energy_bins == 1:
        return np.zeros(len(current), dtype=int)
    # Never split identical energies across separate coherent groups.
    _, inverse = np.unique(energies, return_inverse=True)
    mass = np.bincount(inverse, weights=current)
    groups = np.floor((np.cumsum(mass)-.5*mass)*energy_bins/current.sum()).astype(int)
    return groups[inverse]


def calculate_probe(end, current_uA, energy_eV, *, ray_ids=None, mode_ids=None,
                    canonical_shift_inv_nm=None, axial_field_T=None, pixels=512, pitch_nm=.008,
                    pupil_edge_mrad=None, phase_order=4, include_residuals=True, energy_bins=1,
                    smoothing_scale=1., mode_callback=None, tem_scan=False):
    """Reconstruct one specimen probe from positive-current, transmitted rays.

    end is [x_m, y_m, dx/dz, dy/dz]. Energies are scalar or per ray. Input
    weights are absolute µA. Do not renormalize the current after apertures.
    A supplied circular aperture constrains the density estimator, and must
    already contain all the rays. See the accompanying model notes.
    Optional mode_callback(pupil, diagnostic, residual_xy_nm, weights) receives
    each coherent pupil and its translation distribution for multislice.
    Arrays are read-only inputs. Weights sum to one within a mode.
    """
    end, current = np.asarray(end, float), np.asarray(current_uA, float)
    if (current.ndim != 1 or end.shape != (current.size, 4) or not len(current)
            or not np.isfinite(end).all() or not np.isfinite(current).all()
            or np.min(current) <= 0 or not np.isfinite(current.sum())):
        raise ValueError("Finite Nx4 specimen states and N positive absolute currents required")
    energies = np.broadcast_to(np.asarray(energy_eV, float), current.shape)
    ids = np.arange(len(current)) if ray_ids is None else np.asarray(ray_ids)
    if (ids.shape != current.shape or ids.dtype.kind not in "iu" or np.min(ids) < 0
            or len(np.unique(ids)) != len(current) or not np.isfinite(energies).all() or energies.min() <= 0):
        raise ValueError("Require unique nonnegative parent ray IDs and positive finite energies")
    if (type(phase_order) is not int or not 1 <= phase_order <= 6 or type(include_residuals) is not bool
            or not np.isfinite(smoothing_scale) or not .1 <= smoothing_scale <= 4.):
        raise ValueError("Use phase order 1–6, Boolean residual setting and smoothing scale 0.1–4")
    if pupil_edge_mrad is not None and not 0 < pupil_edge_mrad < 500*np.pi:
        raise ValueError("Require a positive forward pupil edge in mrad")
    x, q = _axes(pixels, pitch_nm)
    dq = 1./(pixels*pitch_nm)
    # The multi-exposure TEM camera resolves 128 energy groups. Keep explicit
    # mode IDs and the regular search / GUI defaults unchanged.
    labels = _groups(energies, current, mode_ids, energy_bins, max_bins=128 if tem_scan else 64)
    origin = np.average(end[:, :2], axis=0, weights=current)
    positions = (end[:, :2]-origin)*1e9
    slopes = end[:, 2:]
    directions = slopes/np.sqrt(1.+np.sum(slopes**2, axis=1))[:, None]
    warnings = []
    if axial_field_T is not None:
        if canonical_shift_inv_nm is not None or not np.isfinite(axial_field_T):
            raise ValueError("Specify either one local Bz in T or per-ray canonical shifts")
        # Symmetric gauge relative to the optical axis. Electron charge is -e.
        shift = (-e/h*1e-9*.5*axial_field_T) * np.column_stack((-end[:, 1], end[:, 0]))
        gauge = "Local uniform Bz, symmetric gauge about the optical axis"
    elif canonical_shift_inv_nm is not None:
        shift = np.asarray(canonical_shift_inv_nm, float)
        if shift.shape != positions.shape or not np.isfinite(shift).all():
            raise ValueError("Specify finite Nx2 canonical shifts in cycles/nm")
        gauge = "Supplied per-ray canonical transverse frequency shifts"
    else:
        shift = np.zeros_like(positions)
        gauge = "Free-space mechanical slope approximation"
        warnings.append("No vector potential supplied. Verify a field-free boundary or provide the local gauge.")
    if pupil_edge_mrad is None:
        warnings.append("Pupil support inferred from sampled directions. The physical aperture edge is unverified.")
    intensity = np.zeros((pixels, pixels))
    far = np.zeros_like(intensity)
    angular, diagnostics = [], []
    representative = None
    largest = 0.
    for index, label in enumerate(np.unique(labels)):
        take = labels == label
        if take.sum() < max(8, (phase_order+1)*(phase_order+2)//2):
            raise ValueError("Insufficient rays per mode. Increase sampling or reduce phase order or energy bins.")
        mass = float(current[take].sum())
        w = current[take]/mass
        effective = float(1./(w @ w))
        energy = float(w @ energies[take])
        wavelength = wavelength_nm(energy)
        freq = directions[take]/wavelength + shift[take]
        center = np.average(freq, axis=0, weights=w) if pupil_edge_mrad is None else np.zeros(2)
        sampled = float(np.max(np.linalg.norm(freq-center, axis=1)))
        radius = sampled if pupil_edge_mrad is None else np.sin(pupil_edge_mrad/1000)/wavelength
        if sampled > radius*(1.+1e-10):
            raise ValueError("Accepted rays outside the specified pupil. Check the edge and carrier convention.")
        if radius < 2*dq or np.max(abs(center))+radius >= .5/pitch_nm-dq:
            raise ValueError("Pupil is unresolved or outside the FFT grid. Refine pitch and field of view.")
        if radius >= .25/pitch_nm:
            warnings.append(f"Mode {label} intensity bandwidth may exceed Nyquist. Reduce the pitch.")
        uv = (freq-center)/radius
        powers, coef, residual, fit = _fit_phase(uv, positions[take], w, ids[take], phase_order)
        if effective < max(50, 4*len(coef)) or fit["condition"] > 1e4:
            warnings.append(f"Mode {label} has sparse or poorly conditioned angular sampling.")
        if fit["holdout_rms_nm"] is None or fit["holdout_rms_nm"] > max(.01, 2*fit["residual_rms_nm"]):
            warnings.append(f"Mode {label} phase fit is unstable on held-out rays.")
        if (fit["holdout_vector_rms_nm"] is not None and fit["holdout_rms_nm"] > .001
                and fit["holdout_vector_rms_nm"] < .8*fit["holdout_rms_nm"]):
            warnings.append(f"Mode {label} has a non-gradient angular residual. Check the gauge and source model.")
        bins = np.floor((np.arctan2(uv[:, 1], uv[:, 0]) % (2*np.pi)) * 6/np.pi).astype(int) % 12
        covered = int(np.count_nonzero(np.bincount(bins, weights=w, minlength=12) > .001))
        if covered < 12 or sampled < .9*radius:
            warnings.append(f"Mode {label} has incomplete circular pupil coverage. Check the assumed support.")
        if float(np.ptp(energies[take])) > 2.:
            warnings.append(f"Mode {label} spans over 2 eV. Check narrower energy groups.")
        # Correct the KDE for missing neighbours at the hard circular edge.
        # Keep total transmitted current per group. No fit of an aperture angle
        # from an angular percentile is performed.
        support = np.hypot(q[:, None]-center[1], q-center[0]) <= radius*(1.+1e-13)
        iy, ix = np.nonzero(support)
        grid = np.column_stack((q[ix], q[iy]))
        sigma = max(.8, .5*smoothing_scale*(radius/dq)*effective**(-1./6.))
        counts = _deposit(freq/dq+pixels//2, w, pixels)
        section = (slice(max(0, iy.min()-2), iy.max()+3), slice(max(0, ix.min()-2), ix.max()+3))
        mask = support[section]
        smoothed = ndimage.gaussian_filter(counts[section], sigma, mode="constant")[mask]
        fraction = ndimage.gaussian_filter(mask.astype(float), sigma, mode="constant")[mask]
        density = smoothed/fraction
        density *= mass/density.sum()
        # IFFT has +2πiq·x. Stationary positions equal grad_q S for
        # P=sqrt(I) exp(-2πi S). Here S=radius*sum(coef_nm*u^i*v^j).
        coords = (grid-center)/radius
        phase = np.empty(len(coords))
        for start in range(0, len(coords), 65536):
            block = slice(start, start+65536)
            phase[block] = -2*np.pi*radius*(_basis(coords[block], powers) @ coef)
        pupil = np.zeros_like(far, dtype=complex)
        pupil[iy, ix] = np.sqrt(density)*np.exp(1j*phase)
        unwrapped = np.zeros_like(far)
        unwrapped[iy, ix] = phase
        steps = [abs(np.diff(unwrapped, axis=k))[~np.diff(support, axis=k)].max()
                 for k in (0, 1)]
        max_step = float(max(steps))
        if max_step >= .9*np.pi:
            warnings.append(f"Mode {label} exceeds the phase-sampling margin. Increase the field of view.")
        wave = _wave(pupil)
        power = abs(pupil)**2
        far += power
        angular.append(_angular_distribution(q, power, wavelength))
        image = abs(wave)**2
        if include_residuals:
            if np.max(abs(residual)) >= .5*pixels*pitch_nm:
                raise ValueError("Residual source offsets leave the FFT cell. Increase the field of view.")
            image = _translate(image, residual, w, pitch_nm)
        intensity += image
        if mass > largest:
            largest = mass
            representative = (index, wave, pupil)
        diagnostics.append(dict(mode_id=int(label), current_uA=mass, energy_eV=energy,
                                wavelength_nm=wavelength, span_eV=float(np.ptp(energies[take])),
                                rays=int(take.sum()), effective_rays=effective, occupied_sectors_of_12=covered,
                                sampled_edge_mrad=float(1000*np.arcsin(sampled*wavelength)),
                                center_inv_nm=center.tolist(), radius_inv_nm=float(radius),
                                kde_sigma_inv_nm=float(sigma*dq), max_phase_step_rad=max_step, **fit))
        if mode_callback is not None:
            mode_callback(pupil, diagnostics[-1], residual, w)
    return _result(x, q, intensity, far, angular, representative, diagnostics, warnings,
                   origin_xy_nm=(origin*1e9).tolist(), rays=len(current),
                   effective_rays=float(current.sum()**2/(current @ current)),
                   include_residuals=include_residuals, gauge=gauge,
                   axial_field_T=None if axial_field_T is None else float(axial_field_T),
                   pupil_edge_mrad=None if pupil_edge_mrad is None else float(pupil_edge_mrad),
                   sampled_edge_mrad=max(row["sampled_edge_mrad"] for row in diagnostics),
                   edge_definition=("Supplied circular support about the optical axis" if pupil_edge_mrad is not None
                                    else "Largest sampled radius about each mode's current centroid"))
