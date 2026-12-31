"""Open-beam waists measured from matched specimen-to-receiver histories.

The paraxial B and A zeros describe specimen and angular conjugates. Neither
is used to find extrema in the finite beam. A covariance trace also avoids
counting the zeros of one laboratory coordinate during Larmor rotation.
"""
from __future__ import annotations

from numba import njit
import numpy as np
from scipy.constants import c
from scipy.integrate import cumulative_trapezoid
from scipy.signal import find_peaks

from temsim.fem.projector_transport import ProjectionPaths
from temsim.physics.fei_tip_transport import REST_EV


SCHEMA = "fem-projector-crossovers-v1"
MIN_SHOULDER_RATIO = 1.25
MIN_HALF_SPAN_MM = 1.


@njit(cache=True)
def _accumulate(sums, paths, weights, hit, momentum):
    """Stream current-weighted first and second moments in the original ray order."""
    for i in range(len(hit)):
        if not hit[i] or not weights[i] > 0.:
            continue
        w = weights[i]
        px, py = momentum[i]
        for j in range(paths.shape[1]):
            x, y = paths[i, j]
            sums[j, 0] += w*x
            sums[j, 1] += w*y
            sums[j, 2] += w*x*x
            sums[j, 3] += w*y*y
            sums[j, 4] += w*x*y
            sums[j, 5] += w*(px*x+py*y)
            sums[j, 6] += w*(px*y-py*x)


def _inversions(z, signed):
    """Find sign reversals of the de-rotated input-angle correlation, including exact nodes."""
    scale = np.max(abs(signed))
    ids = np.flatnonzero(abs(signed) > 1.e-10*scale)
    roots = []
    for a, b in zip(ids[:-1], ids[1:]):
        if signed[a]*signed[b] < 0.:
            roots.append(float(z[a]-signed[a]*(z[b]-z[a])/(signed[b]-signed[a])))
    return roots


def _waists(z, covariance, inversions):
    """Require two-sided contraction in both axes with visible radial prominence.

    A small ripple can be a numerical fluctuation or a weak transverse focus.
    Retain those candidates with their measured contrast for inspection.
    """
    rms2 = np.maximum(0., np.trace(covariance, axis1=1, axis2=2))
    rms = np.sqrt(rms2)
    noise = 64*np.finfo(float).eps*float(np.max(rms))
    minima, _ = find_peaks(-rms, prominence=noise)
    peaks, _ = find_peaks(rms, prominence=noise)
    ends = np.r_[0, peaks, len(z)-1]
    waists, other = [], []
    for i in minima:
        j = np.searchsorted(ends, i)
        left, right = ends[j-1:j+1]
        shoulders = np.array([left, right])
        low = float(min(rms[shoulders]))
        ratio = low/max(float(rms[i]), 1.e-15)
        growth = np.linalg.eigvalsh(covariance[shoulders]-covariance[i])
        # The RMS squared is exactly quadratic in field-free drifts. In
        # magnetic fields use this vertex only as a sub-step estimate.
        dz = z[i-1:i+2]-z[i]
        slopes = np.diff(rms2[i-1:i+2])/np.diff(dz)
        curvature = (slopes[1]-slopes[0])/(dz[2]-dz[0])
        position = float(z[i]+.5*(dz[0]-slopes[0]/curvature)) if curvature > 0 else float(z[i])
        nearby = [root for root in inversions if z[left] < root < z[right]]
        row = dict(z_mm=position, from_specimen_mm=position-float(z[0]),
                   bracket_mm=z[[i-1, i+1]].tolist(), measured_z_mm=float(z[i]),
                   measured_rms_um=float(rms[i]*1000.), shoulder_mm=z[shoulders].tolist(),
                   shoulder_ratio=ratio,
                   inversion_z_mm=min(nearby, key=lambda v: abs(v-position)) if nearby else None)
        if ratio < MIN_SHOULDER_RATIO:
            row["reason"] = "shallow minimum"
        elif min(abs(z[shoulders]-position)) < MIN_HALF_SPAN_MM:
            row["reason"] = "insufficient axial span"
        elif np.min(growth) <= 64*np.finfo(float).eps*low**2:
            row["reason"] = "directional focus"
        (other if "reason" in row else waists).append(row)
    return waists, other, rms


def _survey(z, sums, momentum, weights, hit, rotation):
    live = hit & (weights > 0.)
    current = weights[live].sum()
    n = int(live.sum())
    report = dict(schema=SCHEMA, rays=n, current_pA=float(current*1.e6), sample_z_mm=float(z[0]),
                  detector_z_mm=float(z[-1]), min_shoulder_ratio=MIN_SHOULDER_RATIO,
                  min_half_span_mm=MIN_HALF_SPAN_MM, max_step_mm=float(np.diff(z).max()))
    if n < 3:
        return dict(report, status="UNRESOLVED", reason="Fewer than three positive-current receiver hits")
    if not np.isfinite(sums).all() or not np.all(np.diff(z) > 0.):
        raise ValueError("Non-finite or non-monotone projector histories")
    x, y, xx, yy, xy, dot, cross = (sums/current).T
    covariance = np.array([[xx-x*x, xy-x*y], [xy-x*y, yy-y*y]]).transpose(2, 0, 1)
    px, py = np.average(momentum[live], weights=weights[live], axis=0)
    signed = (dot-x*px-y*py)*np.cos(rotation)+(cross-y*px+x*py)*np.sin(rotation)
    inversions = _inversions(z, signed)
    waists, other, rms = _waists(z, covariance, inversions)
    return dict(report, status="MEASURED", count=len(waists), waists=waists, other_minima=other,
                inversion_z_mm=inversions, z_mm=z.tolist(), rms_um=(rms*1000.).tolist(),
                scope="Same positive-current receiver hits on every observation plane. "
                      "Centred radial RMS minimum, transverse covariance growth in both directions at "
                      "both neighbouring peaks, specified minimum radius ratio and axial span. "
                      "Specimen and receiver endpoints excluded. Positions interpolate local RMS squared. "
                      "Inversions independently track signed covariance with specimen canonical direction "
                      "in the design-energy Larmor frame. No single-coordinate sign count.")


def trace_with_crossovers(tracer, states, energy_ev, weights, calibration, *, keep, batch=2048,
                          ids=None, windows=None):
    """Trace each ray once. Keep full-resolution statistics but only display paths on disk."""
    n = len(states)
    z = tracer.z[tracer.obs]
    saved = np.empty((keep, len(z), 2))
    sums = np.zeros((len(z), 7))
    final = np.empty((n, 2))
    stops = np.empty(n, dtype=np.int32)
    hit = np.empty(n, dtype=bool)
    stop_z = np.empty(n)
    checks = []
    energy = np.broadcast_to(energy_ev, n)
    # Canonical specimen momentum and reference rotation use the same
    # electron sign convention and rigidity as the particle integrator.
    scale = .0005*c/np.sqrt(energy*(energy+2.*REST_EV))
    slopes = states[:, 2:]
    direction = slopes/np.sqrt(1.+np.sum(slopes**2, axis=1, keepdims=True))
    momentum = direction + (scale*tracer.sample_bz_t)[:, None]*states[:, [1, 0]]*[1., -1.]
    knots, _, bz = tracer.field_samples
    voltage = calibration["energy_ev"]
    angle = cumulative_trapezoid(bz[:, 0], knots, initial=0.)*(.0005*c/np.sqrt(voltage*(voltage+2.*REST_EV)))
    prefix = None
    if windows:
        from .projector_prefix import prepare, RetryFullTrace
        prefix = prepare(tracer, states, energy, weights, ids, windows, saved, sums, batch)
    offset = prefix.offset if prefix else 0
    for start in range(0, n, batch):
        end = min(n, start+batch)
        part = slice(start, end)
        if prefix:
            try:
                paths = prefix.trace(part)
            except RetryFullTrace:
                return trace_with_crossovers(tracer, states, energy_ev, weights, calibration,
                                             keep=keep, batch=batch)
        else:
            paths = tracer.trace(states[part], energy[part], keep=end-start, check_turns=True)
        if start < keep:
            saved[start:min(end, keep), offset:] = paths.xy_mm[:min(end, keep)-start]
        final[part], stops[part], hit[part], stop_z[part] = (
            paths.final_mm, paths.stop_index, paths.hit, paths.stop_z_mm)
        checks.extend(dict(row, index=row["index"]+start) for row in paths.turn_checks)
        _accumulate(sums[offset:], paths.xy_mm, weights[part], paths.hit, momentum[part])
        del paths
    if prefix:
        prefix.save(saved, sums)
    result = ProjectionPaths(z, saved, final, stops, hit, stop_z, tuple(checks))
    return result, _survey(z, sums, momentum, weights, hit, np.interp(z, knots, angle))


def validate_survey(data, axial, hit, weights):
    """Tie the plotted survey to the detector census and observed axial planes."""
    record = data.get("post_crossovers")
    if record is None:
        return  # Original inserts did not save envelope moments.
    count = int(np.count_nonzero(hit & (weights > 0.)))
    if (record["schema"] != SCHEMA or record["rays"] != count
            or not np.isclose(record["current_pA"], data["detector_pA"], atol=1.e-9, rtol=1.e-10)
            or record["sample_z_mm"] != axial[0] or record["detector_z_mm"] != axial[-1]):
        raise ValueError("Crossover survey and receiver census differ")
    if count < 3 and record["status"] == "UNRESOLVED":
        return
    rms = np.asarray(record["rms_um"])
    if (record["status"] != "MEASURED" or record["count"] != len(record["waists"])
            or not np.array_equal(axial, record["z_mm"]) or rms.shape != axial.shape
            or not np.isfinite(rms).all() or np.any(rms < 0.)):
        raise ValueError("Invalid crossover envelope")
    previous = axial[0]
    for row in record["waists"]:
        i = np.searchsorted(axial, row["measured_z_mm"])
        if (not 0 < i < len(axial)-1 or row["measured_z_mm"] != axial[i]
                or not previous < row["z_mm"] < axial[-1] or not axial[i-1] < row["z_mm"] < axial[i+1]
                or row["measured_rms_um"] != rms[i] or rms[i] > min(rms[i-1], rms[i+1])):
            raise ValueError("Misregistered projector waist")
        previous = row["z_mm"]
