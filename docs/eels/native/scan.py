"""Independent native-channel EELS doublet checks on a 12000 um/eV survey.

Run from the checkout with the survey folder, joint field and a new output
folder. Each test uses distinct entrance histories within that test. Tests
may share histories, so the different assignments are not independent beams.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

# Support "python docs/eels/native/scan.py" without requiring PYTHONPATH.
if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root), str(root / "src")]

from temsim.fem.eels import channels
from temsim.fem.eels_joint import load_result
from temsim.fem.eels_native import require_survey
from temsim.fem.eels_sensor import _comb, sensor
from temsim.fem.resources import limit_worker
from tools.nanoprobe_total_field.eels_refinement import instrument

N = 327680
ASSIGNMENTS = (8231, 8232, 8233)
SPACINGS = (0.50, 0.55, 0.60, 0.65, 0.75)


def _diagnostics(axis, signal, result):
    """Describe the native minimum without moving either maximum or replacing the test."""
    pair = result["channels"]
    out = {"maxima_ev": axis[pair].tolist(), "heights": signal[pair].tolist()}
    if not result["valley_ratios"]:
        return out
    i, j = sorted(pair)
    bottom = i + int(np.argmin(signal[i : j + 1]))
    near = np.flatnonzero(np.abs(axis[i : j + 1] - axis[bottom]) <= 0.005) + i
    height = float(min(signal[i], signal[j]))
    median_ratio = float(np.median(signal[near]) / height)
    out.update(
        spacing_error_ev=float(axis[j] - axis[i] - np.diff(result["lines_ev"])[0]),
        valley_channel=bottom,
        valley_ev=float(axis[bottom]),
        valley_height=float(signal[bottom]),
        neighborhood_channels=len(near),
        median_ratio_5mev=median_ratio,
        isolated_dip_warning=bool(result["resolved"] and median_ratio > 0.20),
    )
    return out


def _read(report, arrays, xy, spacing, noise_seed):
    """Measure integer arrivals, PSF and a single independent signed electronics draw."""
    x, y = xy.T
    pixel, counts = channels(x, y, report["pitch_um"] * 0.001, report["pixels"], report["active_height_mm"])
    axis = arrays["loss_axis_ev"]
    data = {
        "calibrated": arrays["calibrated"],
        "loss_axis_ev": axis,
        "pixel": pixel,
        "counts": counts,
        "detector_x_mm": x,
        "detector_y_mm": y,
    }
    # Match the main two-line experiment exactly. The unshifted blank gets
    # the same 0.50 eV hypothesis, so any successful call there is false.
    anchor = report["sensor"]["peak_ev"]
    lines = [anchor, anchor + (spacing or 0.50)]
    stats, extra = sensor(
        dict(report, detected=int(counts.sum()), emitted=len(pixel)), data, seed=noise_seed, lines_ev=lines
    )
    signal = extra["readout_e"]
    measured, raw = stats["calibration"], stats["raw_calibration"]
    peaks = sorted(stats["peaks"], key=lambda peak: peak["height"], reverse=True)
    dominant = _comb(peaks[:2], lines, signal)
    row = dict(
        spacing_ev=spacing,
        noise_seed=noise_seed,
        blank=spacing == 0,
        hits=stats["detected"],
        uncalibrated_hits=stats["uncalibrated_hits"],
        significant_peaks_ev=[peak["loss_ev"] for peak in peaks],
        **measured,
        **_diagnostics(axis, signal, measured),
        strongest_pair=dominant,
        non_dominant_warning=bool(measured["resolved"] and dominant["channels"] != measured["channels"]),
        raw_calibration=dict(raw, **_diagnostics(axis, counts, raw)),
    )
    return row, {"hits": counts, "psf_e": extra["psf_e"], "readout_e": signal}


def _trace(beam, blade, arrays, ids, shift):
    energy = arrays["energy_ev"][ids] - shift
    rays, _ = beam.trace(arrays["entrance"][ids], energy, blade=blade)
    if np.any((rays[:, 0] != 0) & np.isfinite(rays[:, 4:6]).all(axis=1)):
        raise ValueError("Intercepted EELS trajectory has detector coordinates")
    return rays[:, 4:6].copy()


def scan(report, arrays, beam, blade):
    require_survey(report, 12000)
    if (
        report["target_um_ev"] != 12000
        or report["slit_ev"] is not None
        or report["field"]["digest"] != beam.meta["digest"]
        or report["sensor"]["peak_ev"] is None
    ):
        raise ValueError("Supply a 12000 um/eV survey and its original joint FEM field")
    # Only the independent calibration input is constructed from zero-loss
    # histories. No entrance ID is filtered by a hit, a channel or a current.
    base = np.flatnonzero(arrays["loss_ev"] == 0)
    if len(base) < N:
        raise ValueError(f"Need {N:,} distinct zero-loss entrance histories")
    groups = {seed: np.random.default_rng(seed).choice(base, N, replace=False) for seed in ASSIGNMENTS}
    digests = {}
    for seed, ids in groups.items():
        launches = arrays["source_ids"][ids].astype("<i8")
        if len(np.unique(launches)) != N:
            raise ValueError("Repeated source ID in a single calibration")
        digests[seed] = hashlib.sha256(launches.tobytes()).hexdigest()

    # Trace each identical (entrance ID, shift) pair once. Restore the
    # original permutation before sensor integration and never double-count
    # an ID within a readout. All unshifted trajectories are retraced too.
    unique = np.unique(np.concatenate(list(groups.values())))
    original = _trace(beam, blade, arrays, unique, 0.0)
    replay, _ = channels(
        *original.T, report["pitch_um"] * 0.001, report["pixels"], report["active_height_mm"]
    )
    if not np.array_equal(replay, arrays["pixel"][unique]):
        raise ValueError("Unshifted calibration replay changed detector pixels")
    archive = {"axis_ev": arrays["loss_axis_ev"], "calibrated": arrays["calibrated"]}
    rows = []

    def record(seed, spacing, noise, xy):
        row, traces = _read(report, arrays, xy, spacing, noise)
        key = f"{seed}_{round(spacing * 1000)}meV"
        rows.append(dict(key=key, seed=seed, launches_sha256=digests[seed], **row))
        archive.update({key + "_" + name: trace for name, trace in traces.items()})
        print(key, "hits", row["hits"], "resolved", row["resolved"], row["valley_ratios"], flush=True)

    for index, seed in enumerate(ASSIGNMENTS):
        record(seed, 0.0, 1256 + index, original[np.searchsorted(unique, groups[seed])])
    noise = 1249
    for spacing in SPACINGS:
        seeds = ASSIGNMENTS if spacing == 0.50 else ASSIGNMENTS[:1]
        moved = np.unique(np.concatenate([groups[seed][::2] for seed in seeds]))
        shifted = _trace(beam, blade, arrays, moved, spacing)
        for seed in seeds:
            ids = groups[seed]
            xy = original[np.searchsorted(unique, ids)]
            xy[::2] = shifted[np.searchsorted(moved, ids[::2])]
            record(seed, spacing, noise, xy)
            noise += 1
    half = [row for row in rows if row["spacing_ev"] == 0.50]
    blanks = [row for row in rows if row["blank"]]
    return {
        "schema": "eels-native-scan-v1",
        "exposure_sha256": report["sha256"],
        "field": beam.meta["digest"],
        "dispersion_um_ev": report["dispersion_um_ev"],
        "n_per_case": N,
        "eligible_histories": len(base),
        "unique_histories": len(unique),
        "notes": (
            "IDs may overlap between cases. Even assignment indices receive the stated loss. "
            "The primary criterion uses the unmodified sensor readout and single-channel minimum. "
            "The +/-5 meV median and strongest pair are diagnostics only. "
            "A resolved blank is a false positive for the 0.50 eV hypothesis."
        ),
        "half_ev_passes": sum(row["resolved"] for row in half),
        "half_ev_clean_passes": sum(
            row["resolved"]
            and not row["non_dominant_warning"]
            and not row["isolated_dip_warning"]
            and not row["uncalibrated_hits"]
            for row in half
        ),
        "half_ev_dip_warnings": sum(row.get("isolated_dip_warning", False) for row in half),
        "half_ev_peak_warnings": sum(row["non_dominant_warning"] for row in half),
        "blank_false_positives": sum(row["resolved"] for row in blanks),
        "cases": rows,
    }, archive


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("high", "field", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output folder")
    limit_worker()
    report, arrays = load_result(args.high)
    summary, data = scan(report, arrays, *instrument(report, args.field))
    text = json.dumps(summary, indent=2, allow_nan=False)
    args.output.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(args.output / "scan.npz", **data)
    (args.output / "scan.json").write_text(text + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
