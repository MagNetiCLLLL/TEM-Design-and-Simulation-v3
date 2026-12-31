"""Energy-resolved elastic STEM images of Si [110] dumbbells from FEM rays."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import fft, ndimage
from scipy.optimize import minimize

from temsim.fem.diffraction import _translate, _wave, calculate_probe

SCHEMA = "temsim-fem-si110-v1"


def load_image(path):
    """Return [001] and [1,-1,0] in nm, fraction [y,x] and metadata."""
    with np.load(Path(path), allow_pickle=False) as data:
        meta = json.loads(str(data["metadata_json"]))
        x, y, fraction = (data[key] for key in ("x_nm", "y_nm", "signal_fraction"))
    if (not isinstance(meta, dict) or meta.get("schema") != SCHEMA
            or any(axis.ndim != 1 or len(axis) < 3 or not np.isrealobj(axis)
                   or not np.isfinite(axis).all() or not np.all(np.diff(axis) > 0) for axis in (x, y))
            or fraction.shape != (len(y), len(x)) or not np.isrealobj(fraction)
            or not np.isfinite(fraction).all() or fraction.min() < 0 or fraction.max() > 1):
        raise ValueError("Invalid Si [110] FEM detector scan")
    return x, y, fraction, meta


def _average(raster, margin, residual_nm, weights, step_nm):
    # Translating the incident wave by +d evaluates the signal at scan+d.
    # Evaluate on a padded scan without wraparound.
    n = len(raster) - 2*margin
    out = np.zeros((n, n))
    spline = ndimage.spline_filter(raster, order=3)
    y, x = np.mgrid[margin:margin+n, margin:margin+n]
    for (dx, dy), w in zip(residual_nm/step_nm, weights, strict=True):
        out += w*ndimage.map_coordinates(spline, [y + dy, x + dx], order=3,
                                         prefilter=False, cval=np.nan)
    if not np.isfinite(out).all() or out.min() < 0 or out.max() > 1:
        raise ValueError("Invalid source average. Refine or enlarge the scan.")
    return out


def _exit_patterns(pupil, energy, potential, pitch_nm, offsets_nm, *,
                   minimum_outer_mrad=None, scan_indices=None, dtype=np.complex64):
    """Yield absolutely normalized, centred diffraction bins before the projection optics."""
    import abtem
    from abtem.core.axes import UnknownAxis

    # TEMsim stores [y,x], abTEM [x,y]. Unit reciprocal norm per incident electron.
    n = len(pupil)
    spectrum = fft.ifftshift(pupil.T / np.linalg.norm(pupil)).astype(dtype)
    q = fft.fftfreq(n, pitch_nm)
    xx, yy = np.meshgrid(offsets_nm, offsets_nm)
    if scan_indices is not None:
        # The scan grid stays in row-major [y, x] order, including its padding.
        xx, yy = xx.ravel()[scan_indices], yy.ravel()[scan_indices]
    for start in range(0, xx.size, 8):
        block = slice(start, start + 8)

        def ramp(axis):
            return np.exp(-2j*np.pi*axis.ravel()[block, None]*q).astype(dtype)

        array = fft.ifft2(spectrum*ramp(xx)[:, :, None]*ramp(yy)[:, None, :])
        wave = abtem.Waves(fft.fftshift(array, axes=(-2, -1)), energy=energy,
                           sampling=pitch_nm*10., ensemble_axes_metadata=[UnknownAxis()])
        cutoff = min(a*k*.5 for a, k in zip(wave.angular_sampling, wave.antialias_cutoff_gpts))
        if minimum_outer_mrad is not None and minimum_outer_mrad >= .9*cutoff:
            raise ValueError("Detector exceeds the antialias margin. Refine the wave sampling.")
        pattern = wave.multislice(potential).diffraction_patterns(max_angle="full", parity="same")
        yield pattern, float(cutoff)


def _scan_mode(pupil, energy, potential, pitch_nm, offsets_nm, detector):
    """Ideal angular integral for numerical reference tests only."""
    values, fluxes = [], []
    for pattern, _ in _exit_patterns(pupil, energy, potential, pitch_nm, offsets_nm,
                                     minimum_outer_mrad=detector[1]):
        values.extend(np.ravel(pattern.integrate_radial(inner=detector[0], outer=detector[1]).array))
        fluxes.extend(np.ravel(pattern.array.sum(axis=(-2, -1), dtype=float)))
    if min(fluxes) < .95 or max(fluxes) > 1.001:
        raise ValueError("Unexpected exit flux. Check the sampling and wave normalization.")
    return np.asarray(values).reshape((len(offsets_nm),)*2), [float(min(fluxes)), float(max(fluxes))]


def _vacuum_peak_xy_nm(intensity, pitch_nm):
    """Refine the sampled maximum of the current-weighted vacuum probe in [x,y]."""
    peak = np.array(np.unravel_index(np.argmax(intensity), intensity.shape))
    if np.any(peak < 3) or np.any(peak >= np.array(intensity.shape)-3):
        raise ValueError("Vacuum peak near the FFT boundary. Enlarge the wave grid.")
    spline = ndimage.spline_filter(intensity/intensity.max(), order=5)

    def loss(delta):
        return -ndimage.map_coordinates(spline, (peak+delta)[:, None], order=5, prefilter=False)[0]

    result = minimize(loss, np.zeros(2), method="Powell", bounds=[(-1., 1.)]*2,
                      options={"xtol": 1.e-7, "ftol": 1.e-13})
    if not result.success or np.max(abs(result.x)) >= .99:
        raise ValueError("Cannot locate the vacuum peak. Refine the wave grid.")
    return (peak + result.x - np.array(intensity.shape)//2)[::-1]*pitch_nm


def _register_vacuum_peak(probe, modes, pitch_nm):
    """Set the scan origin once, before constructing any specimen or detector.

    calculate_probe references all modes to the geometric ray centroid. A
    common Fourier translation adds a constant to every scan position,
    placing the combined vacuum maximum at the requested specimen site.
    This is equivalent to moving the stage in the opposite direction.
    """
    before = _vacuum_peak_xy_nm(probe.intensity, pitch_nm)
    dx, dy = -before
    q = probe.q_inv_nm
    ramp = np.exp(-2j*np.pi*(dx*q[None, :] + dy*q[:, None]))
    translated = []
    intensity = np.zeros_like(probe.intensity)
    for pupil, info, residual, weights in modes:
        shifted = pupil*ramp
        translated.append((shifted, info, residual, weights))
        intensity += _translate(abs(_wave(shifted))**2, residual, weights, pitch_nm)
    after = _vacuum_peak_xy_nm(intensity, pitch_nm)
    if (np.max(abs(after)) > .05*pitch_nm
            or not np.isclose(intensity.sum(), probe.intensity.sum(), rtol=1.e-10, atol=0.)):
        raise ValueError("Vacuum registration failed to centre the peak or preserve current")
    record = dict(method="vacuum-peak-v1", pitch_nm=pitch_nm,
                  sampled_peak_before_xy_nm=probe.metrics["peak_xy_nm"],
                  peak_before_xy_nm=before.tolist(), applied_shift_xy_nm=(-before).tolist(),
                  peak_after_xy_nm=after.tolist())
    return translated, record


def _scan_source(rays, specimen_builder, samples, bins, pixels, pitch_nm, *, register_peak=False, tem_scan=False):
    if (samples < 17 or samples > 129 or samples % 4 != 1 or pixels % 2
            or pitch_nm * pixels < 1.6):
        raise ValueError("Use 17, 21, ... 129 scan points and an even wave grid at least 1.6 nm wide.")
    modes = []
    probe = calculate_probe(
        rays["end"], rays["current_uA"], rays["energy_eV"], ray_ids=rays["ray_ids"],
        axial_field_T=float(rays["axial_field_T"]), pixels=pixels, pitch_nm=pitch_nm,
        energy_bins=bins, phase_order=6, mode_callback=lambda *args: modes.append(args), tem_scan=tem_scan)
    if any(info["max_phase_step_rad"] >= .9*np.pi for _, info, _, _ in modes):
        raise ValueError("Pupil phase undersampled. Enlarge the wave grid or refocus the FEM beam.")
    metrics = probe.metrics
    if register_peak:
        modes, record = _register_vacuum_peak(probe, modes, pitch_nm)
        metrics = dict(metrics, scan_registration=record)
    atoms, half_A = specimen_builder(pixels * pitch_nm * 10.)
    thickness = float(atoms.cell[2, 2])
    axis = np.linspace(-half_A/5., half_A/5., samples)
    step = float(axis[1] - axis[0])
    total = float(np.sum(rays["current_uA"]))
    return modes, atoms, thickness, axis, step, total, metrics


def _mode_grids(modes, atoms, thickness, samples, pixels, pitch_nm, step, *, shift_extent_nm=0.,
                double_precision=False):
    import abtem
    settings = {"fft": "numpy", "device": "cpu", "diagnostics.progress_bar": False}
    if double_precision:
        settings["precision"] = "float64"
    margins = [int(np.ceil(np.max(abs(r))/step))+2 for _, _, r, _ in modes]
    width = 2*((samples//2 + max(margins))*step + shift_extent_nm + .4)
    if width >= pixels*pitch_nm:
        raise ValueError(f"Source shifts approach the specimen edge. Use more than {width/pitch_nm:.2f} pixels.")
    with abtem.config.set(settings):
        potential = abtem.Potential(
            atoms, gpts=(pixels, pixels), slice_thickness=(thickness/4.,)*4,
            parametrization="lobato", projection="infinite", periodic=False, device="cpu").build(lazy=False)
        for idx, (pupil, info, residual, weights) in enumerate(modes):
            margin = margins[idx]
            extent = samples//2 + margin
            shifts = step*np.arange(-extent, extent + 1)
            print(f"Multislice mode {idx+1}/{len(modes)}, {len(shifts)} x {len(shifts)} points", flush=True)
            yield pupil, info, residual, weights, potential, shifts, margin


def contrast(image):
    samples = len(image)
    mid, left, right = samples//2, samples//4, 3*(samples//4)
    line = image[mid]
    weaker = min(line[left], line[right])
    maxima = all(line[i] > max(line[i-1], line[i+1]) for i in (left, right))
    return dict(nominal_columns_both_local_maxima=bool(maxima),
                midpoint_dip_relative_to_weaker_column=float(1.-line[mid]/weaker) if weaker > 0 else None)


def doublet_evidence(detected):
    """Test the pre-registered Si sites and midpoint in an integer DF scan.

    Equal dwell times give a conditional binomial test against the midpoint
    for each peak. Report the two-comparison bound separately from the shape.
    """
    from scipy.special import betainc

    frame = np.asarray(detected)
    if frame.ndim != 2 or frame.dtype.kind not in "iu" or (frame < 0).any():
        raise ValueError("Expected native DF detector counts")
    n = len(frame)
    if frame.shape != (n, n) or n < 5 or n % 4 != 1:
        return dict(status="UNRESOLVED", reason="No registered pair and midpoint on this scan grid")
    left, mid, right = (int(frame[n//2, i]) for i in (n//4, n//2, 3*(n//4)))
    shape = contrast(frame)
    peaks = shape["nominal_columns_both_local_maxima"] and min(left, right) > mid
    p = min(1., 2.*float(betainc(min(left, right), mid+1, .5))) if min(left, right) else 1.
    return dict(status="PASS" if peaks and p < .05 else "UNRESOLVED",
                detected=int(frame.sum()), left=left, midpoint=mid, right=right,
                two_peaks=bool(peaks), p_bound=p, **shape,
                scope="Nominal sites on the central DF line, equal dwell, two one-sided comparisons at 5%.")


def run_image(rays, specimen_builder, *, samples=17, bins=3, pixels=512, pitch_nm=.004):
    """Legacy angular reference for convergence tests. No physical receiver or counts."""
    import abtem
    modes, atoms, thickness, axis, step, total, metrics = _scan_source(
        rays, specimen_builder, samples, bins, pixels, pitch_nm)
    detector = (60., 120.)
    image, records = np.zeros((samples, samples)), []
    for pupil, info, residual, weights, potential, shifts, margin in _mode_grids(
            modes, atoms, thickness, samples, pixels, pitch_nm, step):
        raster, flux = _scan_mode(pupil, info["energy_eV"], potential, pitch_nm, shifts, detector)
        fraction = info["current_uA"]/total
        image += fraction*_average(raster, margin, residual, weights, step)
        records.append(dict(energy_eV=info["energy_eV"], current_fraction=fraction,
                            margin_pixels=margin, transmitted_fraction_range=flux))
    meta = dict(schema=SCHEMA, abtem=abtem.__version__, sample_pA=total*1e6, beam="[110]",
                scan_x="[001]", scan_y="[1,-1,0]", detector_mrad=list(detector),
                thickness_nm=thickness/10., column_separation_nm=float(axis[-1]),
                **contrast(image), modes=records, wave=metrics,
                scope="Static four-plane Si, elastic multislice. No phonons, dose or detector noise.")
    return axis, axis.copy(), image, meta
