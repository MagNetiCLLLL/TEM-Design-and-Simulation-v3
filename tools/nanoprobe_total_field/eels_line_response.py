"""Native vacuum line response from fixed-mesh paired EELS acquisitions.

The object-plane calibration is the primary experiment. A third, selector-only
control starts from the full-spread projector's phase space and resets energy at
the input to the post-column tracking model. Neither control filters by energy.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import PchipInterpolator

from temsim.fem import eels_joint, eels_mesh, eels_sensor, eels_stable, eels_vacuum
from temsim.fem.eels import channels
from temsim.fem.eels_transport import EVENTS
from temsim.fem.resources import limit_worker
from tools.nanoprobe_total_field.eels_audit import recount
from tools.nanoprobe_total_field.eels_refinement import instrument


def paired_check(m, mono, r, real):
    """Check source histories and fixed hardware before comparing either spectrum."""
    c, d = m["column"], r["column"]
    if not (eels_vacuum.is_mono(c) and eels_vacuum.is_vacuum(d) and not eels_vacuum.is_mono(d)):
        raise ValueError("Expected mono then source-spread vacuum exposures")
    for record in (m, r):
        if (
            not eels_mesh.fixed_column(record["column"]) or not eels_mesh.is_fixed(record["field"])
            or not record.get("stable_focus") or record["target_um_ev"] != eels_stable.HIGH_GAIN
            or record["slit_ev"] is not None or record.get("guard_gap_mm") != eels_stable.GUARD_UM * 0.001
            or record["sensor"]["uncalibrated_hits"] or record["events"]["field_domain"]
            or record["sensor"]["psf_fwhm_px"] != eels_sensor.PSF_FWHM_PX
            or record["sensor"]["read_noise_e"] != eels_sensor.READ_NOISE_E
        ):
            raise ValueError("Expected calibrated high-dispersion surveys with matching locked meshes and sensor")
    for key in ("reference_ev", "source_sampling", "emitted", "gun_exit", "C2_transmitted", "sample",
                "source_sha256", "incident_sha256", "illumination_mesh", "paths_sha256", "projector"):
        if c[key] != d[key]:
            raise ValueError(f"Column mismatch in {key}")
    for key in ("field", "drives_a", "pitch_um", "pixels", "active_height_mm", "slit_centre_mm",
                "slit_gap_um", "dispersion_um_ev", "strip_centre_loss_ev", "path_step_mm"):
        if m[key] != r[key]:
            raise ValueError(f"Spectrometer mismatch in {key}")
    for key in ("specimen_ids", "specimen_out_mm", "specimen_current_uA", "loss_axis_ev",
                "calibrated", "reference_loss_ev", "reference_x_mm", "noise_e"):
        if not np.array_equal(mono[key], real[key]):
            raise ValueError(f"Paired inputs differ in {key}")
    if not np.array_equal(mono["pre_calibration_ev"], real["specimen_incident_ev"]):
        raise ValueError("The original gun energies differ")
    if not np.all(mono["specimen_incident_ev"] == c["reference_ev"]) or not np.ptp(real["specimen_incident_ev"]):
        raise ValueError("Invalid object-plane energy assignment")


def entrance_control(r, a, field, output):
    """Keep the exact spread-arm input states and set only the kinetic energy."""
    beam, blade = instrument(r, field, step=0.5)
    if beam.meta != r["field"] or not eels_mesh.is_fixed(beam.meta):
        raise ValueError("Wrong field for the selector-only control")
    count = len(a["source_ids"])
    trace, _ = beam.trace(a["entrance"], np.full(count, beam.energy_ev), blade=blade)
    with Path(output).open("xb") as f:
        np.savez_compressed(
            f, parent=r["sha256"], reference_ev=beam.energy_ev,
            source_ids=a["source_ids"], xy=trace[:, 4:6], stop=trace[:, 0].astype(np.int8),
        )


def replay_control(r, a, path):
    with np.load(path, allow_pickle=False) as f:
        x, y = f["xy"].T
        stop = f["stop"]
        if (
            str(f["parent"]) != r["sha256"] or float(f["reference_ev"]) != r["column"]["reference_ev"]
            or not np.array_equal(f["source_ids"], a["source_ids"])
            or x.shape != a["source_ids"].shape or stop.shape != x.shape
            or np.any((stop < 0) | (stop >= len(EVENTS)))
        ):
            raise ValueError("Selector-only control has different incident trajectories")
    px, counts = channels(x, y, r["pitch_um"] * 0.001, r["pixels"], r["active_height_mm"])
    hit = px >= 0
    if np.any(hit & (stop != 0)):
        raise ValueError("A stopped calibration electron reached the active strip")
    stop[(stop == 0) & ~hit] = EVENTS.index("off_strip")
    events = {name: int(np.count_nonzero(stop == k)) for k, name in enumerate(EVENTS)}
    data = dict(pixel=px, counts=counts, detector_x_mm=x, detector_y_mm=y,
                calibrated=a["calibrated"], loss_axis_ev=a["loss_axis_ev"])
    stats, extra = eels_sensor.sensor(dict(r, detected=int(hit.sum())), data, seed=r["sensor"]["seed"],
                                      weights=a["current_uA"])
    if not np.array_equal(extra["noise_e"], a["noise_e"]) or stats["uncalibrated_hits"] or events["field_domain"]:
        raise ValueError("Unmatched detector or invalid control")
    data.update(extra)
    return data, events


def quantile_shape(q):
    """Signed tail imbalance about the median. Negative means longer on the high-kinetic-energy side."""
    lo, mid, hi = map(float, q)
    return dict(q10_ev=lo, q50_ev=mid, q90_ev=hi, left_ev=mid-lo, right_ev=hi-mid,
                skew=(hi + lo - 2 * mid) / (hi - lo) if hi > lo else None)


def binned_shape(axis, counts):
    """Interpolate the CDF within native pixels. Never rectify signed read noise."""
    if np.any(counts < 0) or not np.all(np.diff(axis) > 0) or not np.isfinite(counts).all() or counts.sum() <= 0:
        raise ValueError("Expected nonnegative channel mass on an increasing energy axis")
    edge = np.r_[axis[0] - (axis[1] - axis[0]) / 2, (axis[1:] + axis[:-1]) / 2,
                 axis[-1] + (axis[-1] - axis[-2]) / 2]
    mass = np.r_[0.0, np.cumsum(counts, dtype=float)]
    levels = np.array([0.1, 0.5, 0.9]) * mass[-1]
    # A quantile can land exactly on a CDF plateau between two islands.
    # Take the midpoint of that interval so mirroring the line flips the skew.
    def inverse(side):
        i = np.searchsorted(mass, levels, side=side) - 1
        return edge[i] + (levels - mass[i]) / counts[i] * (edge[i+1] - edge[i])

    return quantile_shape((inverse("left") + inverse("right")) / 2)


def line(axis, values, valid):
    peak = int(np.argmax(np.where(valid, values, -np.inf)))
    if values[peak] <= 0:
        raise ValueError("No measured peak")
    above = np.flatnonzero(valid & (values >= 0.5 * values[peak]))
    return dict(
        peak_ev=float(axis[peak]), peak_height=float(values[peak]),
        fwhm_ev=eels_sensor._width(axis, values, valid, peak),
        outer_ev=eels_joint.half_span(axis, values, valid, axis[peak]),
        regions=1 + int(np.sum(np.diff(above) > 1)),
    )


def widths(a):
    axis = a["loss_axis_ev"]
    return dict(
        hits=line(axis, a["counts"], a["calibrated"]),
        psf=line(axis, a["psf_e"], a["calibrated"]),
        readout=line(axis, a["readout_e"], a["calibrated"]),
        raw_shape=binned_shape(axis, a["counts"]), psf_shape=binned_shape(axis, a["psf_e"]),
        current_shape=binned_shape(axis, a["weighted_counts"]),
    )


def source_effects(r, a):
    """Exact variance identity on the same accepted IDs, before detector spreading."""
    hit = a["pixel"] >= 0
    e0 = r["column"]["reference_ev"]
    input_ev = e0 - a["specimen_incident_ev"]
    accepted = e0 - a["energy_ev"][hit]
    measured = a["loss_axis_ev"][a["pixel"][hit]]
    error = measured - accepted
    covariance = np.mean((accepted - accepted.mean()) * (error - error.mean()))
    terms = [accepted.var(), error.var(), 2 * covariance]
    np.testing.assert_allclose(sum(terms), measured.var(), rtol=1e-11, atol=1e-16)
    peak = abs(measured - r["sensor"]["peak_ev"]) <= 0.005
    return dict(
        source_shape=quantile_shape(np.quantile(input_ev, [0.1, 0.5, 0.9])),
        accepted_shape=quantile_shape(np.quantile(accepted, [0.1, 0.5, 0.9])),
        incident_sigma_ev=float(input_ev.std()), accepted_sigma_ev=float(accepted.std()),
        channel_sigma_ev=float(measured.std()), residual_sigma_ev=float(error.std()),
        twice_covariance_ev2=float(2 * covariance),
        input_median_at_peak_ev=float(np.median(accepted[peak])),
        peak_window_hits=int(peak.sum()), excluded=int(len(input_ev) - hit.sum()),
    )


def detector_limit(r, a):
    """Pixel-integrated PSF of a point hit at the calibrated zero-energy coordinate."""
    x = float(PchipInterpolator(a["reference_loss_ev"], a["reference_x_mm"])(0.0))
    pitch = r["pitch_um"] * 0.001
    n = r["pixels"]
    response = eels_sensor._spread(
        np.array([n / 2 + x / pitch]), np.zeros(1), n,
        r["active_height_mm"] / pitch, r["sensor"]["psf_fwhm_px"],
    )
    return line(a["loss_axis_ev"], response, a["calibrated"])


def compare(runs, control, out, *, field=None):
    """Recompute every sensor measurement. Optionally acquire the independent entrance control."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    m, mono = eels_joint.load_result(Path(runs) / "mono")
    r, real = eels_joint.load_result(Path(runs) / "spread")
    paired_check(m, mono, r, real)
    if field is not None:
        entrance_control(r, real, field, control)
    entry, events = replay_control(r, real, control)
    result = dict(
        reference_ev=r["column"]["reference_ev"],
        launch_count=r["column"]["emitted"], input_count=r["column"]["sample"],
        selector_control_sha256=hashlib.sha256(Path(control).read_bytes()).hexdigest(),
        mono=dict(recount(m, mono), **widths(mono)),
        spread=dict(recount(r, real), **widths(real)),
        selector_only=dict(events=events, detected=int(entry["counts"].sum()),
                           total_pA=float(entry["weighted_counts"].sum() * 1e6), **widths(entry)),
        pixel_integrated_point=detector_limit(r, real), source=source_effects(r, real),
    )
    for key, report in (("mono", m), ("spread", r)):
        read = result[key]["readout"]
        if (read["fwhm_ev"] != report["sensor"]["fwhm_ev"]
                or read["outer_ev"] != report["measurement"]["half_span_ev"]):
            raise ValueError("Native peak and archive measurement disagree")
    result["local_fwhm_ratio"] = result["spread"]["readout"]["fwhm_ev"] / result["mono"]["readout"]["fwhm_ev"]
    with (out / "channels.csv").open("w", encoding="utf8", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        fields = {"channel": range(len(real["counts"])), "ev": real["loss_axis_ev"],
                  "calibrated": real["calibrated"], "common_noise_e": real["noise_e"]}
        for name, packet in (("mono", mono), ("spread", real), ("selector", entry)):
            for key in ("counts", "psf_e", "readout_e"):
                fields[f"{name}_{key}"] = packet[key]
            fields[f"{name}_pA"] = packet["weighted_counts"] * 1.0e6
        writer.writerow(fields)
        writer.writerows(zip(*fields.values(), strict=True))
    (out / "comparison.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="Folder with the mono and spread exposures")
    parser.add_argument("control", type=Path, help="Selector input control NPZ, new if --field is provided")
    parser.add_argument("out", type=Path, help="New directory for the comparison and all detector channels")
    parser.add_argument("--field", type=Path, help="Trace a new selector-only control using the common field")
    args = parser.parse_args()
    limit_worker()
    results = compare(**vars(args))
    for name in ("mono", "spread", "selector_only"):
        print(name, results[name]["detected"], results[name]["readout"], results[name]["psf_shape"])


if __name__ == "__main__":
    main()
