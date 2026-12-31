"""Replay regulated-source EELS channels, overlap accounting, and paired controls."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from temsim.fem import eels_joint, eels_mesh, eels_survey, eels_vacuum
from temsim.fem.profiles import default_fem_profile, load_profile, input_file, gun_inputs
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.physics import mg_emission as mg
from tools.nanoprobe_total_field.eels_audit import recount
from tools.nanoprobe_total_field.eels_cold import batches, current_profile, native_residuals
from tools.nanoprobe_total_field.eels_line_response import paired_check, widths, detector_limit, source_effects


def surface(dest):
    """Integrate the solved local field directly, holding the electrode potentials fixed."""
    p = load_profile(default_fem_profile())
    geometry = load_profile(input_file(p, "electrodes"))["request"]["cathode_geometry"]
    with np.load(input_file(p, "electric_fem")) as f:
        electric = mg.gun_field(p, f)
    ef, _, _ = gun_inputs(load_profile(input_file(p, "source_profile")), electric, load_bore_table(p, "gun"))
    site = mg.sites(geometry)
    s, c, area = site
    sensitivity = {}
    for sample_nm in (.05, .1, .2):
        field, _ = mg.boundary(ef, site, probe_nm=sample_nm)
        sensitivity[str(sample_nm)] = float(np.dot(mg.supply(field)[0], area)*1.e6)
    field, _ = mg.boundary(ef, site)
    j, d = mg.supply(field)
    amps = np.cumsum(j*area)*1.e6
    np.testing.assert_allclose(amps[-1], p["source_current_uA"], rtol=1.e-11)
    angle = np.rad2deg(np.arctan2(s, c))
    q = np.interp([.5, .95], amps/amps[-1], angle)
    # Preserve extrema of the sampled near-surface field in the summary.
    spans = np.array_split(np.arange(len(j)), 256)
    with (dest/"cap.csv").open("w", encoding="utf8", newline="") as file:
        f = csv.writer(file, lineterminator="\n")
        f.writerow(["angle_deg", "F_min_V_nm", "F_mean_V_nm", "F_max_V_nm", "J_A_m2", "I_cumulative_uA"])
        for k in spans:
            f.writerow([angle[k].mean(), field[k].min(), field[k].mean(), field[k].max(),
                        np.average(j[k], weights=area[k]), amps[k[-1]]])
    return dict(sensitivity_uA_by_offset_nm=sensitivity, d_ev=[d.min(), d.max()], integral_uA=amps[-1],
                current50_deg=q[0], current95_deg=q[1], J_range_A_m2=[j.min(), j.max()])


def partition(reference, arrays, mono):
    """Compare the same IDs with energy spread and with the mono reference.

    Decompose channel variance on common measured arrivals. The 'change'
    includes energy-dependent optics. It need not be independent of the
    mono response or equal to the source energy.
    """
    ids, i, j = np.intersect1d(arrays["source_ids"], mono["source_ids"], assume_unique=True, return_indices=True)
    keep = (arrays["pixel"][i] >= 0) & (mono["pixel"][j] >= 0)
    i, j = i[keep], j[keep]
    measured = arrays["loss_axis_ev"][arrays["pixel"][i]]
    mono_line = mono["loss_axis_ev"][mono["pixel"][j]]
    change = measured-mono_line
    incident = reference-arrays["energy_ev"][i]
    rays = arrays["specimen_out_mm"][np.searchsorted(arrays["specimen_ids"], ids[keep])]
    output = dict(common_hits=len(i))
    for key, w in (("counts", np.ones(len(i))), ("current", arrays["current_uA"][i])):
        w = w/w.sum()

        def sigma(x):
            return np.sqrt(w @ (x-w@x)**2)

        def cov(x, y):
            return w @ ((x-w@x)*(y-w@y))

        cross = 2.*cov(mono_line, change)
        np.testing.assert_allclose(sigma(measured)**2, sigma(mono_line)**2+sigma(change)**2+cross, rtol=1.e-10)
        output[key] = dict(object_rms_nm=1.e6*np.sqrt(w @ np.sum(rays[:, :2]**2, axis=1)),
                           source_sigma_ev=sigma(incident), mono_sigma_ev=sigma(mono_line),
                           measured_sigma_ev=sigma(measured), change_sigma_ev=sigma(change),
                           twice_covariance_ev2=cross, change_minus_incident_sigma_ev=sigma(change-incident))
    return output


def weighted_checks(r, a, pooled):
    """Independent source blocks and leave-one-block-out weighted widths.

    All blocks keep their original currents. No smoothing or secondary
    Poisson draw is applied. The count readout is audited independently.
    """
    from temsim.fem.eels_sensor import _spread
    from tools.nanoprobe_total_field.eels_line_response import line
    axis, valid = a["loss_axis_ev"], a["calibrated"]
    blocks, start = [], 0
    pitch, n = r["pitch_um"]*.001, r["pixels"]
    for row in r["column"]["source_sampling"]["runs"]:
        stop = start+row["emitted"]
        take = (a["source_ids"] >= start) & (a["source_ids"] < stop) & (a["pixel"] >= 0)
        blocks.append(_spread(
            a["detector_x_mm"][take]/pitch + n/2, a["detector_y_mm"][take]/pitch, n,
            r["active_height_mm"]/pitch, r["sensor"]["psf_fwhm_px"], weights=a["current_uA"][take]*1.e6))
        start = stop
    np.testing.assert_allclose(np.sum(blocks, axis=0), pooled, atol=1.e-9, rtol=1.e-11)
    result = dict(raw=line(axis, a["weighted_counts"]*1.e6, valid))
    if len(blocks) > 1:
        other = [line(axis, pooled-x, valid) for x in blocks]
        result["leave_one_out"] = other
        if all(row["fwhm_ev"] is not None for row in other):
            widths = np.array([row["fwhm_ev"] for row in other])
            result["range_ev"] = [widths.min(), widths.max()]
    return result


def audit(runs, dest):
    dest.mkdir(parents=True, exist_ok=True)
    windows = [runs/"spread", runs/"spread-tail1", runs/"spread-tail2"]
    central, joined, record = eels_survey.assemble(windows, runs/"spread-pilot")
    if record != {k: v for k, v in central["survey"].items() if k != "sha256"}:
        raise ValueError("Recomputed survey disagrees with receipt")
    saved = eels_survey.load_survey(windows[0])
    for k, values in joined.items():
        np.testing.assert_array_equal(values, saved[k])
    origin = central["zero_calibration"]["zero_ev"]
    c = central["column"]
    report = dict(survey=record, surface=surface(dest), geometric_probe=c["geometric_probe"],
                  reference_ev=c["reference_ev"], stages={}, frames={})
    for k in ("emitted", "gun_exit", "C2_transmitted", "sample", "passed_projector"):
        report["stages"][k] = dict(count=c[k], pA=c[k+"_pA"])
    _, main = eels_joint.load_result(windows[0])
    mask = np.zeros(c["passed_projector"], dtype=bool)
    centre = eels_survey.peak(main["loss_axis_ev"], main["readout_e"])
    report.update(verification_mode_ev=centre, residual_ev=centre-origin,
                  residual_native_max_ev=central["sensor"]["peak_ev"]-origin,
                  source_effects=source_effects(central, main))
    with (dest/"channels.csv").open("w", encoding="utf8", newline="") as file:
        f = csv.writer(file, lineterminator="\n")
        f.writerow(["exposure", "channel", "hardware_loss_eV", "counts", "psf_e", "readout_e", "pA"])
        for path in windows+[runs/name for name in ("spread-pilot", "mono", "mono-fixed", "baseline", "wide")]:
            r, a = eels_joint.load_result(path)
            name = path.name
            if (not eels_mesh.fixed_column(r["column"]) or r["field"] != central["field"]
                    or not eels_vacuum.is_vacuum(r["column"])):
                raise ValueError("Different mesh or vacuum path")
            item = report["frames"][name] = recount(r, a)
            x = a["loss_axis_ev"]
            hit = a["pixel"] >= 0
            item.update(range_ev=[x[0], x[-1]], dispersion_um_ev=r["dispersion_um_ev"],
                        edge_hits=[int(a["counts"][:16].sum()), int(a["counts"][-16:].sum())])
            for i in range(len(x)):
                f.writerow([name, i, x[i], int(a["counts"][i]), a["psf_e"][i], a["readout_e"][i],
                            a["weighted_counts"][i]*1.e6])
            if path in windows:
                item["additional_unique"] = int((hit & ~mask).sum())
                mask |= hit
            if name == "mono-fixed":
                paired_check(r, a, central, main)
                report["same_currents"] = partition(c["reference_ev"], main, a)
            if name in ("baseline", "wide"):
                if r["column"] != c or any(not np.array_equal(a[k], main[k]) for k in
                                          ("source_ids", "energy_ev", "entrance", "current_uA")):
                    raise ValueError("Coverage check needs the same entrance particles")
                item.update(only_in_survey=int((mask & ~hit).sum()), only_in_control=int((hit & ~mask).sum()))
            if name in ("spread", "mono", "mono-fixed", "baseline", "wide", "spread-pilot"):
                item["widths"] = widths(a)
                item["weighted_psf"], profile = current_profile(r, a)
                if name in ("spread", "mono", "mono-fixed"):
                    np.savetxt(dest/(name+"-response.csv"),
                               np.column_stack((x, a["counts"], a["readout_e"], profile)), delimiter=",",
                               header="loss_eV,hits,readout_e,weighted_psf_pA", comments="")
                item["half"] = native_residuals(r, a)
            if name in ("spread", "mono"):
                item["batches"] = batches(r, a)
                if "mg_relay" in c:
                    item["weighted_checks"] = weighted_checks(r, a, profile)
            if name == "mono":
                if not eels_vacuum.is_mono(r["column"]) or r["strip_centre_loss_ev"] != 0.:
                    raise ValueError("Expected on-axis mono reference")
                item["point_response"] = detector_limit(r, a)
    np.testing.assert_equal(mask.sum(), record["distinct_hits"])
    loss = c["reference_ev"]-main["energy_ev"]-origin
    x = joined["relative_ev"]
    report.update(entrance_range_ev=[loss.min(), loss.max()], coverage_ev=[x.min(), x.max()],
                  missing_projector_ids=int((~mask).sum()),
                  missing_pA=float(main["current_uA"][~mask].sum()*1.e6),
                  residual_end_hits=int(joined["counts"][-32:].sum()))
    with (dest/"survey.csv").open("w", encoding="utf8", newline="") as file:
        f = csv.writer(file, lineterminator="\n")
        f.writerow(joined)
        f.writerows(zip(*joined.values()))
    if "psf_pA" in joined:
        from tools.nanoprobe_total_field.eels_line_response import line
        report["composite_weighted"] = line(x, joined["psf_pA"], np.ones(len(x), bool))
    report["tail"] = {str(cut): dict(hits=int(joined["counts"][x >= cut].sum()),
                                     pA=float(joined["current_pA"][x >= cut].sum()))
                      for cut in (.3, .5, 1., 1.5, 2., 2.5, 3.)}
    (dest/"validation.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(report["stages"], record, report["tail"], flush=True)
    for k, v in report["frames"].items():
        print(k, v["detected"], v["total_pA"], v["fwhm_ev"], v.get("weighted_psf", {}).get("fwhm_ev"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("dest", type=Path)
    audit(**vars(parser.parse_args()))
