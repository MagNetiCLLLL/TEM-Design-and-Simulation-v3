"""Independent vacuum zero and shifted, overlapping high-gain detector frames."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares
from scipy.special import expit

from temsim.fem import eels_joint, eels_mesh, eels_sensor, eels_stable, eels_vacuum
from temsim.physics.mg_emission import METHOD

OFFSETS = (0., 1.6, 3.2)
SCHEMA = "mg-fixed-mesh-offset-survey-v1"


def peak(axis, signal):
    """Locate the asymmetric maximum, without changing any measured channel or width.

    Fit a free hot edge and cold slope to the detector profile only. The
    initial reference band is fixed in hardware coordinates for all runs.
    """
    keep = (axis >= .4) & (axis <= .83)
    x, counts = axis[keep], signal[keep]
    if len(x) < 40 or not np.isfinite(counts).all() or counts.max() <= 10.:
        raise ValueError("Insufficient measured zero-loss counts")
    scale = counts.max()

    def on_loss(params):
        height, edge, broad, ratio = params
        model = height*np.exp((edge-x)/broad)*expit((x-edge)/(ratio*broad))
        return (model-counts/scale)/np.sqrt(1./scale+model)
    fit = least_squares(on_loss, [1.5, .55, .2, .15], bounds=([.3, .43, .06, .03], [5., .68, .6, .5]))
    if not fit.success or np.any(fit.active_mask):
        raise ValueError("Vacuum peak is outside the independent reference band")
    _, edge, broad, ratio = fit.x
    return float(edge+ratio*broad*np.log((1.-ratio)/ratio))


def zero(report, arrays):
    column = report["column"]
    if (not eels_mesh.fixed_column(column) or not eels_mesh.is_fixed(report["field"])
            or not eels_vacuum.is_vacuum(column) or eels_vacuum.is_mono(column)
            or column["source_sampling"]["method"] != METHOD
            or report["strip_centre_loss_ev"] != eels_stable.CENTRE_LOSS_EV
            or not report.get("stable_focus") or report["target_um_ev"] != eels_stable.HIGH_GAIN
            or report["sensor"]["uncalibrated_hits"]):
        raise ValueError("Expected independent, unshifted MG calibration")
    return dict(zero_ev=peak(arrays["loss_axis_ev"], arrays["readout_e"]),
                detector_max_ev=report["sensor"]["peak_ev"], method="logistic edge times exponential",
                emitted=column["emitted"], hits=report["detected"], pilot_sha256=report["sha256"],
                seed=column["illumination_seed"])


def stitch(frames, origin, *, pitch_um, height_mm, psf_fwhm_px, current_response=False):
    """Reconstruct one contribution per launch ID, independent of incident energy.

    Prefer the measured hit closest to its own strip centre. Use the
    original pixel centres up to each midpoint and assign contributions
    to the nearest composite channel there. Independent frame noise is
    copied once per retained pixel. The per-exposure files remain native.
    """
    if len(frames) != len(OFFSETS):
        raise ValueError("Incomplete offset survey")
    cuts = np.r_[-np.inf, origin+(np.array(OFFSETS[:-1])+OFFSETS[1:])*.5, np.inf]
    winner = np.full(len(frames[0]["pixel"]), -1, dtype=np.int8)
    best = np.full(len(winner), np.inf)
    axes, noise, windows = [], [], []
    for i, a in enumerate(frames):
        x, p = a["loss_axis_ev"], a["pixel"]
        lo, hi = map(int, np.searchsorted(x, cuts[i:i+2]))
        if not lo < hi or (i and not x[0] < cuts[i]) or (i+1 < len(frames) and not cuts[i+1] < x[-1]):
            raise ValueError("Incomplete coverage between exposure windows")
        axes.append(x[lo:hi])
        noise.append(a["noise_e"][lo:hi])
        hit = p >= 0
        windows.append(dict(start=lo, stop=hi, hits=int(hit.sum()), new_ids=int((hit & (winner < 0)).sum())))
        distance = abs(x[p]-origin-OFFSETS[i])
        take = hit & (distance < best)
        best[take], winner[take] = distance[take], i

    axis = np.concatenate(axes)
    delta = np.diff(axis)
    if not np.all(delta > 0.) or delta.max() > 2.1*np.median(delta):
        raise ValueError("Non-monotone axis or missing channels at the seam")
    edges = .5*(axis[1:]+axis[:-1])
    pitch = pitch_um*.001
    counts = np.zeros(len(axis), dtype=np.int64)
    current = np.zeros_like(axis)
    signal = np.zeros_like(axis)
    psf_current = np.zeros_like(axis)
    weights = frames[0]["current_uA"]
    for i, (a, w) in enumerate(zip(frames, windows)):
        take = winner == i
        x = a["loss_axis_ev"]
        mapped = np.searchsorted(edges, x)
        p = a["pixel"][take]
        channels = mapped[p]
        err = abs(axis[channels]-x[p])
        if err.max(initial=0.) > 1.1*np.median(delta):
            raise ValueError("Detected event outside the composite energy range")
        w.update(retained=int(take.sum()), remapped=int((err > 0).sum()),
                 maximum_remap_ev=float(err.max(initial=0.)))
        counts += np.bincount(channels, minlength=len(axis))
        current += np.bincount(channels, weights=weights[take], minlength=len(axis))
        # Spread on the physical strip first. Only then transfer its
        # selected-electron channel response to the calibrated spectrum.
        psf = eels_sensor._spread(a["detector_x_mm"][take]/pitch + len(x)/2, a["detector_y_mm"][take]/pitch,
                                  len(x), height_mm/pitch, psf_fwhm_px)
        signal += np.bincount(mapped, weights=psf, minlength=len(axis))
        if current_response:
            weighted = eels_sensor._spread(
                a["detector_x_mm"][take]/pitch + len(x)/2, a["detector_y_mm"][take]/pitch,
                len(x), height_mm/pitch, psf_fwhm_px, weights=weights[take]*1.e6)
            psf_current += np.bincount(mapped, weights=weighted, minlength=len(axis))

    union = np.logical_or.reduce([a["pixel"] >= 0 for a in frames])
    if (not np.array_equal(winner >= 0, union) or counts.sum() != union.sum()
            or not np.isclose(current.sum(), weights[union].sum(), rtol=1.e-12, atol=0)):
        raise ValueError("Inconsistent unique detector hits or absolute current")
    out = dict(relative_ev=axis-origin, counts=counts, psf_e=signal, readout_e=signal+np.concatenate(noise),
               current_pA=current*1.e6)
    if current_response:
        if psf_current.sum() > out["current_pA"].sum()*(1.+1.e-12):
            raise ValueError("Finite strip cannot create current")
        out["psf_pA"] = psf_current
    audit = dict(segments=windows, distinct_hits=int(union.sum()), distinct_pA=float(weights[union].sum()*1.e6),
                 retained_hits=int(counts.sum()), retained_pA=float(current.sum()*1.e6),
                 omitted_hits=0, duplicate_hits=0)
    return out, audit


def assemble(windows, pilot):
    reference, signals = eels_joint.load_result(pilot)
    calibration = zero(reference, signals)
    origin = calibration["zero_ev"]
    if len(windows) != len(OFFSETS):
        raise ValueError("Incomplete high-gain survey")
    received = [eels_joint.load_result(path) for path in windows]
    first, phases = received[0]
    # Reload the recorded magnet setting after independently checking the fit.
    # Different BLAS builds can vary by a few ulps in the last iteration.
    actual = first["strip_centre_loss_ev"]
    if not np.isclose(origin, actual, rtol=0., atol=1.e-7):
        raise ValueError("Strip centre differs from the independent zero")
    calibration["zero_ev"] = origin = actual

    def seeds(r):
        return {row["seed"] for row in r["column"]["source_sampling"]["runs"]}

    if first["column"].get("mg_relay") != reference["column"].get("mg_relay"):
        raise ValueError("Independent reference and production must use the same Normal relay")
    if seeds(first) & seeds(reference):
        raise ValueError("The peak calibration must use independent emissions")
    noises = {reference["sensor"]["seed"]}
    for (r, a), shift in zip(received, OFFSETS):
        if (not eels_mesh.fixed_column(r["column"])
                or not eels_vacuum.is_vacuum(r["column"]) or eels_vacuum.is_mono(r["column"])
                or r["column"]["source_sampling"]["method"] != METHOD
                or r["column"] != first["column"] or r["field"] != reference["field"]
                or r.get("strip_centre_loss_ev") != origin+shift or r["sensor"]["uncalibrated_hits"]
                or r["events"]["field_domain"] or r.get("guard_gap_mm") != eels_stable.GUARD_UM/1000
                or r["sensor"]["seed"] in noises
                or any(r["sensor"][k] != reference["sensor"][k] for k in ("read_noise_e", "psf_fwhm_px"))
                or any(not np.array_equal(a[k], phases[k]) for k in
                       ("source_ids", "entrance", "current_uA", "energy_ev"))):
            raise ValueError("Inconsistent column, field, sensor or zero calibration")
        noises.add(r["sensor"]["seed"])
    arrays, audit = stitch([a for _, a in received], origin, pitch_um=first["pitch_um"],
                           height_mm=first["active_height_mm"], psf_fwhm_px=first["sensor"]["psf_fwhm_px"],
                           current_response="mg_relay" in first["column"])
    for segment, (r, _) in zip(audit["segments"], received):
        segment.update(sha256=r["sha256"], centre_ev=r["strip_centre_loss_ev"], noise_seed=r["sensor"]["seed"])
    audit.update(schema=SCHEMA, zero_calibration=calibration)
    return first, arrays, audit


def publish(windows, pilot):
    """Attach an independently checkable derived spectrum to the central exposure."""
    report, arrays, audit = assemble(windows, pilot)
    base = Path(windows[0])
    data = base/"survey.npz"
    np.savez_compressed(data, **arrays, receipt=json.dumps(audit, sort_keys=True, allow_nan=False))
    report.update(zero_calibration=audit["zero_calibration"],
                  survey=dict(audit, sha256=hashlib.sha256(data.read_bytes()).hexdigest()))
    tmp = base/"result.json.tmp"
    tmp.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    tmp.replace(base/"result.json")
    print("Extended EELS survey", audit["retained_hits"], "retained of", audit["distinct_hits"], flush=True)


def load_survey(directory):
    """Fast GUI read, bound to the central exposure, pilot and all tail receipts."""
    base = Path(directory)
    report = json.loads((base/"result.json").read_text(encoding="utf8"))
    audit = report["survey"].copy()
    path = base/"survey.npz"
    if (audit.pop("sha256") != hashlib.sha256(path.read_bytes()).hexdigest()
            or audit["schema"] != SCHEMA or audit["segments"][0]["sha256"] != report["sha256"]
            or audit["zero_calibration"] != report["zero_calibration"]
            or audit["zero_calibration"]["zero_ev"] != report["strip_centre_loss_ev"]):
        raise ValueError("Unmatched extended EELS survey")
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    if json.loads(str(data.pop("receipt"))) != audit or data["counts"].sum() != audit["retained_hits"]:
        raise ValueError("Inconsistent survey metadata or detector counts")
    return data
