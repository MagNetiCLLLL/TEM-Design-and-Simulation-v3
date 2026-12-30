"""Measured post-column spectra and a three-energy acceptance experiment.

No source labels, energy bins or software loss windows are used in detecting
a ray. Tests of separation and selectivity come after the physical readout.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator
from scipy.signal import find_peaks

from .eels_magnets import inputs_sha256
from .eels_transport import EVENTS, build


SCHEMA = "eels-fem-transfer-v1"


def calibrate(beam, *, centre_ev=0.0, slit_ev=None):
    """Independent on-axis energy sweep. Calibrate the blades and physical channels."""
    g = beam.geometry
    # A biased high-dispersion prism centres a different kinetic energy
    # on the strip. Keep every result on the common projector loss scale.
    offset = getattr(beam, "centre_loss_ev", 0.0)
    if offset and slit_ev is not None:
        raise ValueError("A biased zero-loss survey cannot select a band")
    e0 = beam.energy_ev - offset
    small = np.array([-1.0, -0.25, 0.0, 0.25, 1.0])
    rays, _ = beam.trace(np.zeros((len(small), 4)), e0 - small)
    if np.any(rays[:, 0]):
        raise ValueError("The EELS calibration pencils are obstructed")
    slit_gain, gain = (rays[3, 3:5] - rays[1, 3:5]) / 0.5
    if not (slit_gain < 0 < gain and abs(rays[2, 4]) < 0.1 * g.pitch_mm):
        raise ValueError("EELS alignment or magnetic polarity is inconsistent")
    half = g.pixels * g.pitch_mm / 2
    # Calibrate the usable detector interval with a separate set of rays.
    losses = np.linspace(-half / gain * 1.02, half / gain * 1.02, 257)
    points, _ = beam.trace(np.zeros((len(losses), 4)), e0 - losses)
    reaches = (points[:, 0] == 0) & (abs(points[:, 5]) <= g.height_mm / 2)
    mid = len(losses) // 2
    lo = max(np.flatnonzero(~reaches[:mid]), default=-1) + 1
    hi = mid + min(np.flatnonzero(~reaches[mid:]), default=len(losses) - mid)
    x = points[lo:hi, 4]
    if len(x) < 9 or not np.all(np.diff(x) > 0):
        raise ValueError("No monotone dispersive EELS calibration interval")
    pixel_mm = (np.arange(g.pixels) + 0.5) * g.pitch_mm - half
    support = (pixel_mm >= x[0]) & (pixel_mm <= x[-1])
    axis = PchipInterpolator(x, losses[lo:hi])(np.clip(pixel_mm, x[0], x[-1]))
    # Extend the display axis linearly at either edge for empty channels only.
    for side, neighbor, valid in ((0, 1, pixel_mm < x[0]), (-1, -2, pixel_mm > x[-1])):
        slope = (losses[lo:hi][neighbor] - losses[lo:hi][side]) / (x[neighbor] - x[side])
        axis[valid] += slope * (pixel_mm[valid] - x[side])
    blade = np.array([-0.5, 0.5]) * g.max_gap_mm
    if slit_ev is not None:
        if not 0.05 <= slit_ev <= 200.0 or not 0.0 <= centre_ev <= 200.0:
            raise ValueError("Requested slit energy or width outside the calibrated range")
        edges = centre_ev + np.array([-0.5, 0.5]) * slit_ev
        limits, _ = beam.trace(np.zeros((2, 4)), e0 - edges)
        blade = np.sort(limits[:, 3])
        if not np.isfinite(blade).all() or blade[1] <= blade[0] or max(abs(blade)) > g.max_gap_mm / 2:
            raise ValueError("Cannot place both physical blades in the slit travel")
    if offset:
        axis += offset
        losses += offset
    calibration = dict(
        slit_centre_mm=float(blade.mean()),
        slit_gap_um=float(np.diff(blade)[0] * 1000),
        slit_um_ev=float(abs(slit_gain) * 1000),
        dispersion_um_ev=float(gain * 1000),
        ev_per_pixel=float(g.pitch_mm / gain),
        pitch_um=g.pitch_mm * 1000,
        pixels=g.pixels,
        active_height_mm=g.height_mm,
        aperture_mm=g.aperture_mm,
        slit_s_mm=next(s for s, name in g.stations if name == "Slit"),
        slit_ev=slit_ev,
        centre_ev=centre_ev,
        calibration_interval_ev=[float(losses[lo]), float(losses[hi - 1])],
    )
    if offset:
        calibration["strip_centre_loss_ev"] = offset
    return (
        calibration,
        blade,
        dict(loss_axis_ev=axis, calibrated=support, reference_loss_ev=losses[lo:hi], reference_x_mm=x),
    )


def channels(x, y, pitch_mm, n, height_mm):
    """Quantize only finite hits inside the central active strip (other strips idle)."""
    x, y = np.asarray(x), np.asarray(y)
    valid = (x >= -pitch_mm * n / 2) & (x < pitch_mm * n / 2) & (np.abs(y) <= height_mm / 2)
    pixel = np.full(len(x), -1, dtype=np.int32)
    pixel[valid] = np.minimum(np.floor(x[valid] / pitch_mm + n / 2), n - 1).astype(np.int32)
    return pixel, np.bincount(pixel[valid], minlength=n)


def acquire(beam, states, energy_ev, *, slit_ev=None, centre_ev=0.0, keep=0, guard_gap_mm=None, blade_trim_um=None):
    """Measure any incident ensemble in entrance coordinates without class labels.

    Supply one row [x_mm,y_mm,dx/ds,dy/ds] and one kinetic energy per
    electron. Use this entry point for distributions other than the test comb.
    """
    calibration, blade, arrays = calibrate(beam, centre_ev=centre_ev, slit_ev=slit_ev)
    if blade_trim_um is not None:
        # Positive trim moves a physical edge towards +x. Dispersion at the
        # slit is negative. Keep the nominal target window fixed for scoring.
        trim = np.asarray(blade_trim_um, dtype=float)
        if slit_ev is None or trim.shape != (2,) or not np.all(abs(trim) <= 1.0):
            raise ValueError("Supply two trims within ±1 µm for a selected band")
        blade += trim * 0.001
        if blade[1] <= blade[0] or np.max(np.abs(blade)) > beam.geometry.max_gap_mm / 2:
            raise ValueError("Trim closes or displaces the slit outside its travel")
        calibration.update(
            blade_trim_um=trim.tolist(),
            slit_centre_mm=float(blade.mean()),
            slit_gap_um=float(np.diff(blade)[0] * 1000),
        )
    if guard_gap_mm is not None:
        if slit_ev is not None or not 0 < guard_gap_mm <= beam.geometry.max_gap_mm:
            raise ValueError("Choose a survey guard or an energy window within the slit travel")
        blade = np.array([-0.5, 0.5]) * guard_gap_mm
        calibration.update(guard_gap_mm=guard_gap_mm, slit_gap_um=1000.0 * guard_gap_mm)
    result, paths = beam.trace(states, energy_ev, blade=blade, keep=keep)
    event = result[:, 0].astype(np.int8)
    x, y = result[:, 4], result[:, 5]
    g = beam.geometry
    pixel, counts = channels(x, y, g.pitch_mm, g.pixels, g.height_mm)
    event[(event == 0) & (pixel < 0)] = 7
    if np.any((event == 0) != (pixel >= 0)):
        raise ValueError("Stopped particles reached the spectrum")
    # The measured slit entrance precedes either blade intercept.
    front = result[:, 2]
    events = {name: int(np.sum(event == i)) for i, name in enumerate(EVENTS)}
    at_slit = int(np.isfinite(front).sum())
    report = dict(
        calibration,
        events=events,
        emitted=len(states),
        entered=len(states) - events["entrance"],
        at_slit=at_slit,
        passed_slit=at_slit - events["slit"],
        detected=events["detected"],
        stations=g.stations,
        voltage_kv=beam.energy_ev * 0.001,
        path_step_mm=float(np.max(np.diff(g.s))),
        strip_index=2,
    )
    report.update(beam.magnet_report())
    arrays.update(
        entrance=np.asarray(states),
        energy_ev=np.broadcast_to(energy_ev, len(states)),
        s_mm=g.s,
        xy_mm=paths,
        pixel=pixel,
        counts=counts,
        slit_x_mm=front,
        slit_mid_mm=result[:, 3],
        stop_s_mm=g.s[result[:, 1].astype(int)],
        event=event,
        detector_x_mm=x,
        detector_y_mm=y,
    )
    return report, arrays


def _peaks(counts, axis):
    """Find maxima and half-prominence widths on the unlabelled integer spectrum."""
    if not counts.any():
        return []
    peaks, fit = find_peaks(counts, prominence=max(4.0, 0.12 * counts.max()), width=(None, None))
    left = np.interp(fit["left_ips"], np.arange(len(axis)), axis)
    right = np.interp(fit["right_ips"], np.arange(len(axis)), axis)
    return [
        dict(channel=int(i), height=int(counts[i]), loss_ev=float(axis[i]), fwhm_ev=float(b - a))
        for i, a, b in zip(peaks, left, right)
    ]


def _readout(report, arrays):
    """Find peaks and limits of the measurement without using any input labels."""
    counts = arrays["counts"]
    peaks = _peaks(counts, arrays["loss_axis_ev"])
    depth = []
    for a, b in zip(peaks, peaks[1:]):
        depth.append(float(np.min(counts[a["channel"] : b["channel"] + 1]) / min(a["height"], b["height"])))
    separation = min((b["channel"] - a["channel"] for a, b in zip(peaks, peaks[1:])), default=None)
    errors = []
    if report["events"]["field_domain"] or report["events"]["turned"]:
        errors.append("Rays left the calibrated transport domain")
    if np.any(counts[~arrays["calibrated"]]):
        errors.append("Uncalibrated channels populated")
    if not counts.any():
        errors.append("No electrons detected")
    return dict(peaks=peaks, valley_ratios=depth, separation_px=separation), errors


def assess(report, arrays):
    """Evaluate the blinded spectrum first. Then cross-check each input population."""
    measurement, errors = _readout(report, arrays)
    if "entrance_sha256" in report:
        return dict(
            measurement,
            lines=[],
            status="INCOMPLETE" if errors else "MEASURED",
            reason=" · ".join(errors) if errors else "Imported beam · detector counts only",
        )
    peaks = measurement["peaks"]
    axis = arrays["loss_axis_ev"]
    values = report["spacing_ev"] * np.arange(3)
    pixels, truth = arrays["pixel"], arrays["source_line"]
    lines = []
    for i, energy in enumerate(values):
        group = truth == i
        selected = pixels[group & (pixels >= 0)]
        hits = len(selected)
        assigned = np.argmin(abs(axis[selected, None] - values), axis=1)
        measured = [p for p in peaks if np.argmin(abs(values - p["loss_ev"])) == i]
        lines.append(
            dict(
                loss_ev=float(energy),
                emitted=int(group.sum()),
                detected=hits,
                passed_slit=int(np.sum(group & np.isfinite(arrays["slit_x_mm"]) & (arrays["event"] != 4))),
                mean_px=float(selected.mean()) if hits else None,
                mean_loss_ev=float(axis[selected].mean()) if hits else None,
                fwhm_ev=measured[0]["fwhm_ev"] if len(measured) == 1 else None,
                purity=float(np.mean(assigned == i)) if hits else None,
            )
        )
    inserted = report["slit_ev"] is not None
    if inserted:
        wanted = abs(values - report["centre_ev"]) <= report["slit_ev"] / 2
        if wanted.sum() != 1:
            errors.append("Selection test requires one line inside the requested band")
        else:
            for row, inside in zip(lines, wanted):
                throughput = row["passed_slit"] / row["emitted"]
                if inside and (throughput < 0.90 or row["detected"] / row["emitted"] < 0.90):
                    errors.append("Target transmission below 90%")
                if not inside and throughput > 0.01:
                    errors.append("Out-of-band leakage above 1%")
        status = "REJECTED" if errors else "SELECTED"
        success = "One line transmitted at ≥90%, leakage ≤1% per other line"
    else:
        if len(peaks) != 3 or any(row["fwhm_ev"] is None for row in lines):
            errors.append(f"{len(peaks)} prominent peaks, three distinct lines required")
        if (measurement["separation_px"] or 0) < 3 or max(measurement["valley_ratios"], default=1.0) > 0.2:
            errors.append("Require ≥3 channels and valleys ≤20%")
        if any(row["detected"] < 0.9 * row["emitted"] or (row["purity"] or 0.0) < 0.95 for row in lines):
            errors.append("Require ≥90% detected and ≥95% correctly assigned per line")
        if any(
            row["mean_loss_ev"] is not None
            and abs(row["mean_loss_ev"] - row["loss_ev"])
            > max(0.5 * report["ev_per_pixel"], 0.02 * report["spacing_ev"])
            for row in lines
        ):
            errors.append("Measured line centroid outside tolerance")
        status = "FAIL" if errors else "PASS"
        success = "Three separated detector peaks with verified energy assignments"
    return dict(measurement, status=status, reason=" · ".join(errors) if errors else success, lines=lines)


def _experiment(beam, states, energy, truth, slit_ev, centre_ev, **source):
    keep = min(len(states), 60)
    report, arrays = acquire(beam, states, energy, slit_ev=slit_ev, centre_ev=centre_ev, keep=keep)
    x, y, bx, by = beam.magnets[0].grid(n=301)
    arrays.update(
        source_line=truth,
        line=truth[:keep],
        field_x_mm=x,
        field_y_mm=y,
        field_mt=np.hypot(bx, by) * report["prism_current_a"] * 1000,
    )
    report.update(
        schema=SCHEMA,
        **source,
        scope="Post-column entrance. Linear 2D magnet FEM with finite axial envelopes. "
        "Central strip, no detector PSF, auxiliary electrostatic drives grounded.",
    )
    report.update(assess(report, arrays))
    return report, arrays


def measure(entrance, *, voltage_kv=300.0, slit_ev=None, centre_ev=0.0, refine=False):
    """Trace an unweighted entrance file. Previous labels and hits are ignored."""
    path = Path(entrance)
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as data:
            if not {"entrance", "energy_ev"}.issubset(data.files):
                raise ValueError("The entrance NPZ must contain entrance and energy_ev")
            states, energy = data["entrance"], data["energy_ev"]
    if (
        states.ndim != 2
        or states.shape[1] != 4
        or not 1 <= len(states) <= 1_000_000
        or energy.shape != (len(states),)
        or type(refine) is not bool
        or any(a.dtype.kind not in "iuf" or not np.isfinite(a).all() for a in (states, energy))
        or np.any(energy <= 0)
    ):
        raise ValueError("Expected finite entrance rows [x_mm, y_mm, dx/ds, dy/ds] and positive kinetic eV")
    beam = build(voltage_kv, refine=refine)
    return _experiment(
        beam,
        states.astype(float),
        energy.astype(float),
        np.zeros(len(states), np.int8),
        slit_ev,
        centre_ev,
        entrance_sha256=digest,
        entrance_name=path.name,
        refine=refine,
        seed=None,
        spacing_ev=None,
        angle_mrad=None,
        source_fwhm_ev=None,
        source_sigma_um=None,
    )


def run(
    *,
    voltage_kv=300.0,
    count=30000,
    spacing_ev=10.0,
    source_fwhm_ev=0.30,
    source_sigma_um=0.10,
    angle_mrad=0.15,
    slit_ev=None,
    centre_ev=0.0,
    refine=False,
    seed=1249,
):
    """Inject a randomized three-energy beam with finite source extent and spread."""
    if (
        type(count) is not int
        or not 300 <= count <= 1000000
        or not 0.05 <= spacing_ev <= 100.0
        or not 0 <= source_fwhm_ev <= 10.0
        or not 0 <= source_sigma_um <= 1000.0
        or not 0 <= angle_mrad <= 3.0
        or not 0 <= centre_ev <= 200.0
        or type(refine) is not bool
    ):
        raise ValueError("Invalid EELS entrance experiment")
    beam = build(voltage_kv, refine=refine)
    rng = np.random.default_rng(seed)
    truth = rng.permutation(np.arange(count) % 3).astype(np.int8)
    phase = rng.uniform(-np.pi, np.pi, count)
    slope = np.tan(angle_mrad * 0.001) * np.sqrt(rng.random(count))
    states = np.column_stack(
        (rng.normal(0.0, source_sigma_um * 0.001, (count, 2)), slope * np.cos(phase), slope * np.sin(phase))
    )
    energy = (
        beam.energy_ev - spacing_ev * truth + rng.normal(0.0, source_fwhm_ev / np.sqrt(8 * np.log(2)), count)
    )
    return _experiment(
        beam,
        states,
        energy,
        truth,
        slit_ev,
        centre_ev,
        refine=refine,
        seed=seed,
        spacing_ev=spacing_ev,
        source_sigma_um=source_sigma_um,
        angle_mrad=angle_mrad,
        source_fwhm_ev=source_fwhm_ev,
    )


def save_result(directory, report, arrays):
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=False)
    data = folder / "electrons.npz"
    np.savez_compressed(data, **arrays)
    payload = dict(report, sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    (folder / "result.json").write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def load_result(directory):
    """Reject corrupt, stale or inconsistent detector receipts before plotting."""
    folder = Path(directory)
    record = json.loads((folder / "result.json").read_text(encoding="utf8"))
    data = folder / "electrons.npz"
    if record["schema"] != SCHEMA or record["sha256"] != hashlib.sha256(data.read_bytes()).hexdigest():
        raise ValueError("Inconsistent EELS detector archive")
    magnets = record["magnets"]
    digest = inputs_sha256()
    if (
        [m["kind"] for m in magnets] != ["prism", "quad"]
        or type(record["refine"]) is not bool
        or any(m["inputs_sha256"] != digest or m["refinement"] != int(record["refine"]) for m in magnets)
    ):
        raise ValueError("EELS magnet and assembly inputs have changed, rerun the measurement")
    with np.load(data, allow_pickle=False) as packet:
        a = dict(packet)
    n = record["emitted"]
    imported = "entrance_sha256" in record
    if (
        a["entrance"].shape != (n, 4)
        or a["loss_axis_ev"].shape != (record["pixels"],)
        or a["calibrated"].shape != a["loss_axis_ev"].shape
        or a["xy_mm"].shape != (min(n, 60), len(a["s_mm"]), 2)
        or a["line"].shape != (min(n, 60),)
        or any(
            a[name].shape != (n,)
            for name in (
                "energy_ev",
                "source_line",
                "pixel",
                "event",
                "slit_x_mm",
                "slit_mid_mm",
                "stop_s_mm",
                "detector_x_mm",
                "detector_y_mm",
            )
        )
        or (record["spacing_ev"] is None) != imported
        or not np.array_equal(np.unique(a["source_line"]), [0] if imported else [0, 1, 2])
    ):
        raise ValueError("EELS readout dimensions or entrance groups changed")
    pixel, counts = channels(
        a["detector_x_mm"],
        a["detector_y_mm"],
        record["pitch_um"] * 0.001,
        record["pixels"],
        record["active_height_mm"],
    )
    front = int(np.isfinite(a["slit_x_mm"]).sum())
    events = {key: int(np.sum(a["event"] == i)) for i, key in enumerate(EVENTS)}
    if (
        events != record["events"]
        or sum(events.values()) != record["emitted"]
        or record["entered"] != record["emitted"] - events["entrance"]
        or not np.array_equal(a["pixel"], pixel)
        or not np.array_equal(a["counts"], counts)
        or not np.array_equal(a["event"] == 0, pixel >= 0)
        or not np.all(np.diff(a["loss_axis_ev"]) > 0)
        or not np.array_equal(a["line"], a["source_line"][: len(a["line"])])
        or counts.sum() != record["detected"]
        or front != record["at_slit"]
        or front - events["slit"] != record["passed_slit"]
        or any(record[k] != v for k, v in assess(record, a).items())
    ):
        raise ValueError("EELS readout does not match the recorded trajectories")
    return record, a
