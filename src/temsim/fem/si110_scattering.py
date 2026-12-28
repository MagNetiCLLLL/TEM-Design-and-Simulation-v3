"""Mode-resolved Si exit distributions for a centred, circular detector column.

Each FFT bin is retained at its exact squared lattice radius. The projector is
axisymmetric and the specimen translates beneath a fixed, on-axis probe.
No collection angles or detector efficiencies enter the scattering calculation.
"""
from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from temsim.fem.si110 import _exit_patterns, _mode_grids, _scan_source


def translation_matrix(samples, margin, residual, weights, step):
    """Positive bilinear offsets, preserving flux before shot sampling."""
    weights = np.asarray(weights, float)
    residual = np.asarray(residual, float)
    if (residual.shape != (len(weights), 2) or not np.isfinite(residual).all()
            or not np.all(weights >= 0.) or abs(weights.sum()-1.) > 1.e-10 or step <= 0):
        raise ValueError("Invalid distribution of incoherent translations")
    span = samples + 2*margin
    delta = residual/step + margin
    if np.any(delta < 0.) or np.any(delta >= 2*margin):
        raise ValueError("Extend the padded scan before translating the source")
    integer = np.floor(delta).astype(int)
    frac = delta-integer
    kernel = np.zeros((2*margin+1,)*2)
    for dx in (0, 1):
        for dy in (0, 1):
            w = weights*(1.-abs(frac[:, 0]-dx))*(1.-abs(frac[:, 1]-dy))
            np.add.at(kernel, (integer[:, 1]+dy, integer[:, 0]+dx), w)
    iy, ix = np.nonzero(kernel)
    y, x = np.mgrid[0:samples, 0:samples]
    cols = (y.ravel()[:, None] + iy)*span + x.ravel()[:, None] + ix
    rows = np.broadcast_to(np.arange(samples**2)[:, None], cols.shape)
    data = np.broadcast_to(kernel[iy, ix], cols.shape)
    return csr_matrix((data.ravel(), (rows.ravel(), cols.ravel())),
                      shape=(samples**2, span**2))


def radius_groups(n):
    i = np.arange(n, dtype=np.int64) - n//2
    radius2 = i[:, None]**2+i**2
    squared, labels = np.unique(radius2.ravel(), return_inverse=True)
    return squared, labels.ravel()


def _used_offsets(mix):
    """Keep every padded position contributing to at least one dwell, in scan order."""
    return np.flatnonzero(mix.getnnz(axis=0))


def exit_modes(rays, specimen_builder, *, samples=17, bins=3, pixels=512, pitch_nm=.004,
               register_peak=False, multislice="cpu-fp32"):
    """Yield a positive probability table [scan y, scan x, outgoing momentum radius].

    Optionally reference the incident scan to its combined vacuum peak.
    The default preserves the historical geometric-centroid reference.
    """
    import abtem
    if multislice not in ("cpu-fp32", "cpu-fp64", "cuda-fp64"):
        raise ValueError("Unknown Si [110] multislice backend")
    fp64 = multislice != "cpu-fp32"
    xp = np
    if multislice == "cuda-fp64":
        import cupy as xp
    modes, atoms, thickness, axis, step, total, metrics = _scan_source(
        rays, specimen_builder, samples, bins, pixels, pitch_nm, register_peak=register_peak)
    shift_extent = np.max(np.abs(metrics["scan_registration"]["applied_shift_xy_nm"])) if register_peak else 0.
    if fp64:
        checks = []
        metrics = dict(metrics, multislice=dict(backend=multislice, library=xp.__name__,
                                               version=xp.__version__, cpu_checks=checks))
    squared, labels = radius_groups(pixels)
    for pupil, info, residual, weights, potential, shifts, margin in _mode_grids(
            modes, atoms, thickness, samples, pixels, pitch_nm, step, shift_extent_nm=shift_extent,
            double_precision=fp64):
        mix = translation_matrix(samples, margin, residual, weights, step)
        # Empty columns are padding only. No small-weight threshold is used.
        used = _used_offsets(mix)
        mix = mix[:, used]
        print(f"Multislice positions with nonzero weight: {len(used)}/{len(shifts)**2}", flush=True)
        # Only occupied rings inside the propagation bandwidth need storage.
        # Keep the tiny out-of-band tail in the missing-flux budget.
        raster = None
        offset = 0
        if fp64:
            from .si110_fp64 import fp64_patterns
            patterns = fp64_patterns(pupil, info["energy_eV"], potential, pitch_nm, shifts, used,
                                     xp=xp, checks=checks)
        else:
            patterns = _exit_patterns(pupil, info["energy_eV"], potential, pitch_nm, shifts,
                                      scan_indices=used)
        for pattern, cutoff in patterns:
            ax, ay = pattern.angular_sampling
            if not pattern.fftshift or not np.isclose(ax, ay) or pattern.shape[-2:] != (pixels, pixels):
                raise ValueError("Need centred square diffraction samples on a common angular grid")
            if raster is None:
                theta = np.sqrt(squared)*float(ax)
                count = int(np.searchsorted(theta, cutoff, side="right"))
                raster = np.empty((len(used), count), dtype=float)
            for wave in pattern.array:
                histogram = np.bincount(labels, weights=wave.ravel(), minlength=len(squared))
                raster[offset] = histogram[:count]
                offset += 1
        if offset != len(raster):
            raise ValueError("Incomplete multislice grid")
        flux = raster.sum(axis=1)
        if not np.isfinite(raster).all() or np.min(raster) < 0 or flux.min() < .95 or flux.max() > 1.00001:
            raise ValueError("Exit distribution is inconsistent with unit incident electron flux")
        # Remove only positive FFT roundoff (single precision). Lost flux stays lost.
        raster /= np.maximum(flux[:, None], 1.)
        probability = (mix @ raster).reshape(samples, samples, -1)
        del raster
        meta = dict(energy_eV=info["energy_eV"], current_uA=info["current_uA"], sample_pA=total*1.e6,
                    cutoff_mrad=cutoff, current_fraction=info["current_uA"]/total,
                    margin_pixels=margin, transmitted_fraction_range=[float(flux.min()), float(flux.max())],
                    abtem=abtem.__version__, thickness_nm=thickness/10., wave=metrics,
                    pixels=pixels, pitch_nm=pitch_nm)
        yield axis, theta[:count], probability, meta
