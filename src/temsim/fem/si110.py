"""Energy-resolved elastic STEM images of Si [110] dumbbells from FEM rays."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy import fft, ndimage

from temsim.fem.diffraction import calculate_probe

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
                   minimum_outer_mrad=None, scan_indices=None):
    """Yield absolutely normalized, centred diffraction bins before the projection optics."""
    import abtem
    from abtem.core.axes import UnknownAxis

    # TEMsim stores [y,x], abTEM [x,y]. Unit reciprocal norm per incident electron.
    n = len(pupil)
    spectrum = fft.ifftshift(pupil.T / np.linalg.norm(pupil)).astype(np.complex64)
    q = fft.fftfreq(n, pitch_nm)
    xx, yy = np.meshgrid(offsets_nm, offsets_nm)
    if scan_indices is not None:
        # The scan grid stays in row-major [y, x] order, including its padding.
        xx, yy = xx.ravel()[scan_indices], yy.ravel()[scan_indices]
    for start in range(0, xx.size, 8):
        block = slice(start, start + 8)

        def ramp(axis):
            return np.exp(-2j*np.pi*axis.ravel()[block, None]*q).astype(np.complex64)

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


def _scan_source(rays, specimen_builder, samples, bins, pixels, pitch_nm):
    import abtem

    if (samples < 17 or samples > 129 or samples % 4 != 1 or pixels % 2
            or pitch_nm * pixels < 1.6):
        raise ValueError("Use 17, 21, ... 129 scan points and an even wave grid at least 1.6 nm wide.")
    modes = []
    probe = calculate_probe(
        rays["end"], rays["current_uA"], rays["energy_eV"], ray_ids=rays["ray_ids"],
        axial_field_T=float(rays["axial_field_T"]), pixels=pixels, pitch_nm=pitch_nm,
        energy_bins=bins, phase_order=6, mode_callback=lambda *args: modes.append(args))
    if any(info["max_phase_step_rad"] >= .9*np.pi for _, info, _, _ in modes):
        raise ValueError("Pupil phase undersampled. Enlarge the wave grid or refocus the FEM beam.")
    atoms, half_A = specimen_builder(pixels * pitch_nm * 10.)
    thickness = float(atoms.cell[2, 2])
    axis = np.linspace(-half_A/5., half_A/5., samples)
    step = float(axis[1] - axis[0])
    total = float(np.sum(rays["current_uA"]))
    return modes, atoms, thickness, axis, step, total, probe.metrics


def _mode_grids(modes, atoms, thickness, samples, pixels, pitch_nm, step):
    import abtem
    with abtem.config.set({"fft": "numpy", "device": "cpu", "diagnostics.progress_bar": False}):
        potential = abtem.Potential(
            atoms, gpts=(pixels, pixels), slice_thickness=(thickness/4.,)*4,
            parametrization="lobato", projection="infinite", periodic=False, device="cpu").build(lazy=False)
        for idx, (pupil, info, residual, weights) in enumerate(modes):
            margin = int(np.ceil(np.max(abs(residual))/step)) + 2
            extent = samples//2 + margin
            shifts = step*np.arange(-extent, extent + 1)
            if shifts[-1] + .4 >= pixels*pitch_nm*.5:
                raise ValueError("Source shifts approach the specimen edge. Enlarge the wave grid.")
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
