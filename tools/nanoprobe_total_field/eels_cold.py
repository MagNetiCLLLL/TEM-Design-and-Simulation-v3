"""Source-only controls and native EELS batch diagnostics for the vacuum cold FEG pair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

from temsim.fem import eels_joint, eels_sensor
from temsim.fem.gun_beam import kinetic_eV
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, gun_inputs, input_file, load_profile, paired_tip_population
from temsim.physics import cold_feg_sampling as cf
from temsim.physics.fem_source_sampling import angular_quadrature
from tools.nanoprobe_total_field.eels_audit import recount
from tools.nanoprobe_total_field.eels_line_response import binned_shape, line, paired_check, quantile_shape, widths


def theory(field):
    d = float(cf.slope(field))
    p = cf.KT/d
    mode = cf.KT*np.log(p/(1-p))

    def log_j(x):
        return x/d - np.logaddexp(0., x/cf.KT)

    def crossing(x):
        return log_j(x) - log_j(mode) + np.log(2.)

    lo, hi = brentq(crossing, -10., mode), brentq(crossing, mode, 1.)
    return dict(field_V_nm=field, d_ev=d, mode_ev=mode, fwhm_ev=hi-lo, low_ev=lo, high_ev=hi,
                mean_ev=-np.pi*cf.KT/np.tan(np.pi*p), sigma_ev=np.pi*cf.KT/np.sin(np.pi*p))


def families(ids, weights):
    grouped = np.bincount(ids, weights=weights)
    return dict(unique=int(np.count_nonzero(grouped)), effective=grouped.sum()**2/(grouped @ grouped))


def control(profile, n, seed):
    """Same old band and same site IDs. Only the prescribed launch energy label changes here."""
    source = load_profile(input_file(profile, "source_profile"))
    with np.load(input_file(profile, "original_source")) as z:
        phase, w, digest = paired_tip_population(z["phase"], z["weight_uA"], sampling=source.get("source_sampling"))
    if digest != profile["source_phase_current_sha256"]:
        raise ValueError("Installed tip differs")
    with np.load(input_file(profile, "electric_fem")) as z:
        ef, _, _ = gun_inputs(source, z, load_bore_table(profile, "gun"))
    x = phase[::2]
    normal = x[:, :3]/(cf.R_NM*1e-9) + [0., 0., 1.]
    un = np.sum(normal*x[:, 3:], axis=1)[:, None]
    volt = np.array([cf.field_at(*row, ef)[0] for row in x[:, :3]])
    old = kinetic_eV(x[:, 3:])-volt
    _, _, field, _, amps = cf.cap_table(phase, w, ef)
    _, weights, parents, bands = angular_quadrature(phase, w, cf.R_NM, n, seed)
    selected = np.flatnonzero(bands == 0)[::2]
    i = parents[selected]
    # Matched source-only diagnostic. No energy here is substituted in the physical trace.
    rng = np.random.default_rng(seed+9000)
    d = cf.slope(field)
    frozen = cf.total_ev(rng.random(len(x)), d)
    fresh = cf.total_ev(rng.random(len(i)), d[i])
    apex = -cf.field_at(0., 0., cf.FIELD_NM*1e-9, ef)[3]*1.e-9
    result = dict(
        apex=theory(apex), reference_field=theory(4.34), installed_pairs=len(x), prescribed_uA=amps.sum(),
        normal_ev=np.average(kinetic_eV(un), weights=amps),
        tangent_ev=np.average(kinetic_eV(x[:, 3:]-un*normal), weights=amps),
        legacy_offset_ev=np.average(old, weights=amps), field_range_V_nm=[field.min(), field.max()],
        diagnostic_pairs=len(i), historical_band0=families(i, weights[selected]),
    )
    edges = np.arange(-3000, 3001)*.001
    series = [(edges[:-1]+edges[1:])/2]
    for key, loss in (("legacy", -old[i]), ("frozen_young", -frozen[i]), ("fresh_young", -fresh)):
        counts = np.histogram(loss, edges)[0]
        q = np.quantile(loss, [.1, .5, .9])
        core = counts[(series[0] >= q[0]) & (series[0] <= q[-1])]
        series.append(counts)
        result[key] = dict(
            quantiles=quantile_shape(q), energy_draws=len(np.unique(loss)),
            empty_fraction=float((core == 0).mean()),
            adjacent_variation=float(abs(np.diff(core)).sum()/(2.*core.sum())),
            outside=int(len(loss)-counts.sum()),
        )
    return result, np.column_stack(series)


def batches(r, a):
    """One independent read-noise draw per scramble. No peak window or deconvolution."""
    c = r["column"]
    axis, valid = a["loss_axis_ev"], a["calibrated"]
    start = 0
    records = []
    psf = np.zeros_like(axis)
    for row in c["source_sampling"]["runs"]:
        stop = start + row["emitted"]
        subset = (a["source_ids"] >= start) & (a["source_ids"] < stop)
        data = {k: a[k][subset] for k in ("detector_x_mm", "detector_y_mm", "pixel")}
        hit = data["pixel"] >= 0
        data.update(counts=np.bincount(data["pixel"][hit], minlength=len(axis)),
                    loss_axis_ev=axis, calibrated=valid)
        _, extra = eels_sensor.sensor(dict(r, detected=int(hit.sum())), data, seed=row["seed"]+100000)
        psf += extra["psf_e"]
        records.append(dict(row, hits=int(hit.sum()), contribution_pA=a["current_uA"][subset][hit].sum()*1e6,
                            noise_seed=row["seed"]+100000,
                            **line(axis, extra["readout_e"], valid)))
        start = stop
    np.testing.assert_allclose(psf, a["psf_e"], atol=1.e-8, rtol=1.e-11)
    if start != c["emitted"] or sum(b["hits"] for b in records) != r["detected"]:
        raise ValueError("Missing scramble")
    return records


def native_residuals(r, a):
    """Report both half-height crossings and the contributing source families."""
    hit = a["pixel"] >= 0
    accepted = a["pixel"][hit]
    x, y = a["loss_axis_ev"], a["readout_e"]
    i = int(np.argmax(y))
    half = y[i]*.5
    left = np.flatnonzero((np.arange(len(y)) < i) & (y < half) & a["calibrated"])
    right = np.flatnonzero((np.arange(len(y)) > i) & (y < half) & a["calibrated"])
    if not len(left) or not len(right):
        raise ValueError("Half height is truncated by the detector")
    def cross(j, k):
        return x[j] + (x[k]-x[j])*(half-y[j])/(y[k]-y[j])
    lo = cross(left[-1], left[-1]+1)
    hi = cross(right[0], right[0]-1)
    np.testing.assert_allclose(hi-lo, r["sensor"]["fwhm_ev"], atol=1e-12)
    q = np.quantile(accepted, [.1, .9])
    core = a["counts"][int(q[0]):int(q[1])+1].astype(float)
    ess = families(a["source_ids"][hit]//2, a["current_uA"][hit])
    return dict(low_half_ev=lo, peak_ev=x[i], high_half_ev=hi,
                left_ev=x[i]-lo, right_ev=hi-x[i],
                adjacent_variation=abs(np.diff(core)).sum()/(2.*core.sum()),
                empty_fraction=float((core == 0).mean()), active_pairs=ess)


def current_profile(r, a):
    """Expected PSF current from the same impacts. Read noise is measured in electrons only."""
    hit = a["pixel"] >= 0
    n = r["pixels"]
    pitch = r["pitch_um"]*.001
    axis = a["loss_axis_ev"]
    raw = np.bincount(a["pixel"][hit], weights=a["current_uA"][hit]*1.e6, minlength=n)
    np.testing.assert_allclose(raw, a["weighted_counts"]*1.e6, rtol=1e-11, atol=1e-12)
    psf = eels_sensor._spread(
        a["detector_x_mm"][hit]/pitch + n/2, a["detector_y_mm"][hit]/pitch, n,
        r["active_height_mm"]/pitch, r["sensor"]["psf_fwhm_px"], weights=a["current_uA"][hit]*1.e6)
    if psf.sum() > raw.sum()*(1.+1.e-12):
        raise ValueError("PSF cannot create current")
    return dict(detected_pA=raw.sum(), psf_pA=psf.sum(), shape=binned_shape(axis, psf),
                **line(axis, psf, a["calibrated"])), psf


def coverage_check(runs, out, r, a, name, dispersion):
    broad, b = eels_joint.load_result(runs/name)
    if (broad["column"] != r["column"] or broad["field"] != r["field"]
            or broad["target_um_ev"] != dispersion or broad["slit_ev"] is not None
            or broad["events"]["field_domain"] or broad["sensor"]["uncalibrated_hits"]
            or any(not np.array_equal(b[name], a[name]) for name in
                   ("source_ids", "entrance", "energy_ev", "current_uA", "noise_e"))):
        raise ValueError("Coverage checks require identical upstream particles, mesh and read noise")
    current, psf = current_profile(broad, b)
    np.savetxt(out/(name+".csv"), np.column_stack((b["loss_axis_ev"], b["counts"], b["psf_e"],
                                                  b["noise_e"], b["readout_e"], psf)),
               delimiter=",", header="ev,counts,psf_e,noise_e,readout_e,psf_pA", comments="")
    return {name: dict(recount(broad, b), **widths(b)), name+"_native": native_residuals(broad, b),
            name+"_current": current, name+"_batches": batches(broad, b)}


def audit(runs, out):
    out.mkdir(parents=True, exist_ok=False)
    m, mono = eels_joint.load_result(runs/"mono")
    r, a = eels_joint.load_result(runs/"spread")
    paired_check(m, mono, r, a)
    c = r["column"]
    n, seed = c["emitted"], c["illumination_seed"]
    if c["source_sampling"] != cf.sampling(n, seed) or n & (n-1):
        raise ValueError("Expected a power-of-two Young validation pair")
    profile = load_profile(default_fem_profile())
    summary, hist = control(profile, n, seed)
    _, w, pair, eps = cf.replay(profile, n, seed)
    ids = a["specimen_ids"]
    np.testing.assert_allclose(w[ids], a["specimen_current_uA"], rtol=1e-12, atol=0.)
    error = a["specimen_incident_ev"]-300000.-eps[ids]
    # Check absolute energy at the empty plane before looking at the detector.
    gain_bias = cf.gun_gain_ev()-300000.
    residual = error-gain_bias
    if np.max(abs(residual)) > 1e-5:
        raise ValueError(f"Static-field work residual {np.max(abs(residual))} eV")
    live = a["source_ids"][a["pixel"] >= 0]
    mono_current, mono_psf = current_profile(m, mono)
    spread_current, spread_psf = current_profile(r, a)
    summary.update(coverage_check(runs, out, r, a, "mid", 4800))
    summary.update(coverage_check(runs, out, r, a, "wide", 1600))
    summary.update(source_sampling=c["source_sampling"], launch_energy_draws=len(np.unique(eps)),
                   mono_current=mono_current, spread_current=spread_current,
                   launch_mean_ev=w@eps/w.sum(), max_balance_error_ev=np.max(abs(error)),
                   constant_gain_bias_ev=gain_bias, max_gain_residual_ev=np.max(abs(residual)),
                   gain_error_sigma_ev=error.std(),
                   empty_plane_pairs=families(pair[ids], w[ids]),
                   mono_native=native_residuals(m, mono), spread_native=native_residuals(r, a),
                   active_energy_draws=len(np.unique(eps[live])), mono_batches=batches(m, mono),
                   spread_batches=batches(r, a))
    (out/"source.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n", encoding="utf8")
    np.savetxt(out/"current.csv", np.column_stack((a["loss_axis_ev"], mono_psf, spread_psf)),
               delimiter=",", header="ev,mono_psf_pA,spread_psf_pA", comments="")
    np.savetxt(out/"source.csv", hist, delimiter=",", header="minus_offset_ev,legacy,frozen_young,fresh_young",
               fmt=["%.4f", "%d", "%d", "%d"], comments="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    audit(args.runs, args.output)
