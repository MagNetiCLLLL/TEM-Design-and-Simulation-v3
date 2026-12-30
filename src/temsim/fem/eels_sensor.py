"""Finite indirect EELS strip and signed electronic readout.

The detector measures *arrivals*. Source weights and energy labels are only
consulted after that measurement. See docs/eels/detector.md for the reference
experiment, engineering assumptions, and the distinction between units.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks
from scipy.special import ndtr

from .eels import channels

# Continuous line-spread FWHM of the two-Gaussian mixture, before pixel binning.
PSF_FWHM_PX = 2.5193112714445918
READ_NOISE_E = 0.437
_PSF = ((0.555, 2.245), (0.445, 10.0))  # integrated fractions and component FWHMs in pixels
_FWHM = np.sqrt(8 * np.log(2))


def _spread(x, y, n, height, fwhm, *, weights=None):
    """Integrate each subpixel impact over finite rectangles in pixel units.

    x is measured from the left edge of channel zero. y is about strip centre.
    Discard tails outside the readout. No periodic wrap or edge renormalization.
    Optional current weights are only for a separate expected-current profile.
    """
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != x.shape or not np.isfinite(weights).all() or np.any(weights < 0.):
            raise ValueError("Expected one finite nonnegative current per detector impact")
    result = np.zeros(n)
    for fraction, width in _PSF:
        sigma = width * fwhm / (_FWHM * PSF_FWHM_PX)
        radius = min(n, int(np.ceil(8 * sigma)))
        offsets = np.arange(-radius, radius + 1)
        batch = max(1, 250000 // len(offsets))
        for start in range(0, len(x), batch):
            a, b = x[start : start + batch], y[start : start + batch]
            fy = ndtr((0.5 * height - b) / sigma) - ndtr((-0.5 * height - b) / sigma)
            if weights is not None:
                fy *= weights[start : start + batch]
            indices = np.floor(a).astype(int)[:, None] + offsets
            distances = indices - a[:, None]
            fx = ndtr((distances + 1) / sigma) - ndtr(distances / sigma)
            valid = (indices >= 0) & (indices < n)
            result += np.bincount(indices[valid], (fraction * fx * fy[:, None])[valid], minlength=n)
    return result


def _width(axis, signal, valid, i, fraction=0.5):
    """Interpolate both crossings of a given fraction of the absolute maximum."""
    level = signal[i] * fraction
    crossings = []
    for direction in (-1, 1):
        j = i
        while 0 <= j < len(signal) and valid[j] and signal[j] > level:
            j += direction
        if not 0 <= j < len(signal) or not valid[j]:
            return None
        k = j - direction
        t = (level - signal[j]) / (signal[k] - signal[j])
        crossings.append(axis[j] + t * (axis[k] - axis[j]))
    return float(abs(crossings[1] - crossings[0]))


def _peaks(axis, signal, valid, noise):
    """Blind peak search in the native channels. No smoothing or loss gates."""
    threshold = max(5.0, 5 * noise)
    prominence = np.maximum(threshold, 3 * np.sqrt(np.maximum(0.0, signal) + noise * noise))
    ids, _ = find_peaks(signal, height=threshold, prominence=prominence)
    return [
        dict(
            channel=int(i),
            loss_ev=float(axis[i]),
            height=float(signal[i]),
            fwhm_ev=_width(axis, signal, valid, i),
            fwtm_ev=_width(axis, signal, valid, i, 0.1),
        )
        for i in ids
        if valid[i]
    ]


def _zero(axis, peaks, report):
    """Identify a significant local maximum near zero only when one exists."""
    if report.get("slit_ev") is not None and abs(report["centre_ev"]) > report["slit_ev"] / 2:
        return {}
    window = max(1.0, 2 * np.median(abs(np.diff(axis))))
    candidates = [p for p in peaks if abs(p["loss_ev"]) <= window]
    # A sharp source edge can put the physical maximum several pixels
    # from the reference. Do not choose a closer noise fluctuation.
    return max(candidates, key=lambda p: p["height"], default={})


def _comb(peaks, lines, signal):
    """Check separate measured maxima against known calibration energies."""
    values = np.asarray(lines, dtype=float)
    if (
        values.ndim != 1
        or len(values) < 2
        or not np.isfinite(values).all()
        or not np.all(np.diff(values) > 0)
    ):
        raise ValueError("Supply at least two distinct increasing calibration energies")
    ids = []
    for line in values:
        nearest = min(peaks, key=lambda p: abs(p["loss_ev"] - line), default=None)
        if nearest is None or abs(nearest["loss_ev"] - line) >= 0.5 * np.min(np.diff(values)):
            break
        ids.append(nearest["channel"])
    complete = len(ids) == len(values) and len(set(ids)) == len(values)
    separation = int(min(abs(np.diff(ids)))) if complete else None
    ratios = []
    if complete:
        for a, b in zip(ids, ids[1:]):
            valley = signal[min(a, b) : max(a, b) + 1].min()
            ratios.append(float(max(0.0, valley) / min(signal[a], signal[b])))
    return dict(
        lines_ev=values.tolist(),
        channels=ids,
        separation_px=separation,
        valley_ratios=ratios,
        resolved=bool(complete and separation >= 3 and max(ratios) <= 0.2),
    )


def _selection(loss_ev, hit, front, centre, width, weights):
    losses = np.asarray(loss_ev, dtype=float)
    if (
        losses.shape != hit.shape
        or not np.isfinite(losses).all()
        or not np.isfinite([centre, width]).all()
        or width <= 0
        or np.any(hit & ~front)
    ):
        raise ValueError("Invalid EELS selection reference or slit passage")
    target = abs(losses - centre) <= width / 2

    def metrics(w):
        def fraction(a, b):
            den = w[b].sum()
            return float(w[a].sum() / den) if den > 0 else None

        return dict(
            purity=fraction(target & hit, hit),
            transmission=fraction(target & hit, target & front),
            leakage=fraction(~target & hit, ~target & front),
        )

    result = dict(
        metrics(np.ones(len(hit))),
        target_at_slit=int((target & front).sum()),
        target_detected=int((target & hit).sum()),
        other_detected=int((~target & hit).sum()),
    )
    if weights is not None:
        result["weighted"] = metrics(weights)
    return result


def sensor(
    report,
    arrays,
    *,
    seed=1249,
    loss_ev=None,
    weights=None,
    psf_fwhm_px=PSF_FWHM_PX,
    read_noise_e=READ_NOISE_E,
    lines_ev=None,
):
    """Return (readout report, additional arrays), leaving integer hits unchanged.

    The optional loss_ev and weights have one entry per input electron. loss_ev
    specifies which true loss to use when evaluating a mechanical slit. Supply
    sorted lines_ev only for a separate calibration with known input energies.
    """
    pitch = float(report["pitch_um"]) * 0.001
    height = float(report["active_height_mm"])
    axis = np.asarray(arrays["loss_axis_ev"], dtype=float)
    valid = np.asarray(arrays.get("calibrated", np.ones(axis.shape, bool)), dtype=bool)
    x, y = (np.asarray(arrays[f"detector_{k}_mm"], dtype=float) for k in ("x", "y"))
    if (
        x.ndim != 1
        or x.shape != y.shape
        or axis.ndim != 1
        or len(axis) < 3
        or axis.shape != valid.shape
        or not np.isfinite(axis).all()
        or not (np.all(np.diff(axis) > 0) or np.all(np.diff(axis) < 0))
        or not np.isfinite([pitch, height, psf_fwhm_px, read_noise_e]).all()
        or min(pitch, height) <= 0
        or not 0.0 <= psf_fwhm_px <= len(axis)
        or read_noise_e < 0
    ):
        raise ValueError("Invalid EELS detector geometry, calibration or response")
    n = len(axis)
    pixel, counts = channels(x, y, pitch, n, height)
    hit = pixel >= 0
    if (
        report.get("pixels", n) != n
        or not np.array_equal(pixel, arrays["pixel"])
        or not np.array_equal(counts, arrays["counts"])
        or int(hit.sum()) != report["detected"]
    ):
        raise ValueError("EELS channel counts disagree with detector coordinates")

    # Primary statistics already come from the particle histories. A second
    # Poisson draw here would artificially increase noise in bright channels.
    psf = (
        _spread(x[hit] / pitch + n / 2, y[hit] / pitch, n, height / pitch, psf_fwhm_px)
        if psf_fwhm_px
        else counts.astype(float)
    )
    noise = np.random.default_rng(seed).normal(0.0, read_noise_e, n)
    signal = psf + noise
    extra = dict(psf_e=psf, noise_e=noise, readout_e=signal)
    peaks = _peaks(axis, signal, valid, read_noise_e) if hit.any() else []
    raw = _peaks(axis, counts.astype(float), valid, 0.0)
    zero, ideal = _zero(axis, peaks, report), _zero(axis, raw, report)
    stats = dict(
        seed=int(seed),
        read_noise_e=float(read_noise_e),
        psf_fwhm_px=float(psf_fwhm_px),
        psf_model="Finite two-Gaussian indirect strip",
        detected=int(hit.sum()),
        signal_e=float(psf.sum()),
        readout_sum_e=float(signal.sum()),
        lost_response_e=float(max(0.0, hit.sum() - psf.sum())),
        uncalibrated_hits=int(counts[~valid].sum()),
        peaks=peaks,
        peak_ev=zero.get("loss_ev"),
        fwhm_ev=zero.get("fwhm_ev"),
        fwtm_ev=zero.get("fwtm_ev"),
        raw_fwhm_ev=ideal.get("fwhm_ev"),
        selection=None,
    )
    if lines_ev is not None:
        stats["calibration"] = _comb(peaks, lines_ev, signal)
        stats["raw_calibration"] = _comb(raw, lines_ev, counts)
    if weights is not None:
        weights = np.asarray(weights, dtype=float)
        if weights.shape != hit.shape or not np.isfinite(weights).all() or np.any(weights < 0):
            raise ValueError("Invalid EELS input weights")
        extra["weighted_counts"] = np.bincount(pixel[hit], weights[hit], minlength=n)
    if loss_ev is not None and report.get("slit_ev") is not None:
        front = np.isfinite(arrays["slit_x_mm"]) if "slit_x_mm" in arrays else np.ones(hit.shape, bool)
        if front.shape != hit.shape:
            raise ValueError("Invalid EELS slit-plane array")
        stats["selection"] = _selection(loss_ev, hit, front, report["centre_ev"], report["slit_ev"], weights)
    return stats, extra


def verify_sensor(report, arrays, *, loss_ev=None, weights=None):
    """Recompute the full readout from coordinates and check archived values.

    Supply the same energy-loss definition and weights used in the simulation.
    Detector arrays and measurements are checked independently of the input
    file checksum. This also catches unintentional detector-setting changes.
    """
    recorded = report["sensor"]
    stats, extra = sensor(
        report,
        arrays,
        seed=recorded["seed"],
        loss_ev=loss_ev,
        weights=weights,
        psf_fwhm_px=recorded["psf_fwhm_px"],
        read_noise_e=recorded["read_noise_e"],
        lines_ev=recorded.get("calibration", {}).get("lines_ev"),
    )
    if (
        stats != recorded
        or ("weighted_counts" in arrays) != ("weighted_counts" in extra)
        or any(name not in arrays or not np.array_equal(arrays[name], data) for name, data in extra.items())
    ):
        raise ValueError("EELS response, measurements or weights disagree with the detector replay")
    return stats
