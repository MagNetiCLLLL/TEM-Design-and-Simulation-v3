"""Recount paired Normal B camera trials on the same Si [110] exit wave."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.tem_angular import BRANCH, DEGREE, gradient_fit, object_vectors
from temsim.fem.tem_camera import INSERT_REVISION, load_camera


def _branch(meta):
    """Distinguish hardware revisions even when they share the same projector schema."""
    cal = meta["projection"]["calibration"]
    name = cal.get("branch")
    revision = cal.get("image_corrector", {}).get("revision")
    value = {None: 0, "normal-b-projection-v1": 1, "normal-b-projection-v2": 2,
             BRANCH: 3}.get(name)
    if revision is not None:
        if name != BRANCH or revision != INSERT_REVISION:
            raise ValueError("Unexpected projector branch or insert revision")
        value = 4
    if (value is None or meta["baseline"] != (value == 0)
            or (meta.get("previous", False) and value != 1)
            or (meta.get("equivalent", False) and value != 2)
            or (meta.get("original_insert", False) and value != 3)):
        raise ValueError("Unexpected projector branch")
    return value


def _pixel_metrics(frame, meta):
    """Summarize pixel sampling at the camera without subpixel interpolation."""
    channels = [c["transfer"] for c in meta["transfer"]["channels"]]
    data = dict(max_field_error_pixels=max(c["edge_error_pixels"] for c in channels))
    if meta["mode"] == "imaging":
        y, x = np.nonzero(frame)
        mid = len(frame)//2
        step = meta["transfer"]["object_pixel_nm"]
        outside = np.hypot(y+.5-mid, x+.5-mid)*step > 1.
        total = int(frame.sum())
        core = int(frame[mid-1:mid+1, mid-1:mid+1].sum())
        halo = int(frame[y[outside], x[outside]].sum())
        data.update(centre_2x2_hits=core, centre_2x2_fraction=core/total,
                    outside_1nm_hits=halo, outside_1nm_fraction=halo/total,
                    max_tangential_nm=max(c["max_tangential_nm"] for c in channels))
        if "angular_model" in channels[0]:
            data["angular_check"] = {name: max(c[name] for c in channels) for name in (
                "gradient_rms_nm", "gradient_max_nm", "held_rms_nm", "held_max_nm",
                "max_ring_phase_mismatch_rad")}
    return data


def _harmonics(hits):
    """Azimuthal Fourier components of measured radial and tangential errors.

    The vector RMS includes the positive and negative frequencies. Individual
    components are peak amplitudes. Orders at a single radius include all
    powers of angle and do not directly measure any one aberration coefficient.
    """
    if hits.ndim != 1 or len(hits) < 13 or not np.isfinite(hits).all():
        raise ValueError("Incomplete ring for a sixth-harmonic measurement")
    components = np.stack((hits.real, hits.imag), axis=1)
    amplitude = 2.*abs(np.fft.rfft(components, axis=0, norm="forward"))
    return {str(m): dict(radial_peak_nm=float(amplitude[m, 0]),
                         tangential_peak_nm=float(amplitude[m, 1]),
                         vector_rms_nm=float(np.linalg.norm(amplitude[m])/np.sqrt(2.)))
            for m in (3, 6)}


def _fifth_order(cal, radial, key):
    """Fifth-order coefficients of the whole camera column, with a fit-order check."""
    u = radial[key+"polar_u_rad"]
    phi = radial[key+"polar_phi_rad"]
    raw = object_vectors(radial[key+"polar_xy_mm"], phi, cal)
    rows = []
    for degree in (DEGREE-2, DEGREE, DEGREE+2):
        coeff = gradient_fit(u/u[-1], raw, degree=degree)
        # The ray is the derivative of H, so a sixth-degree wave term
        # contributes a factor of six to its fifth-order displacement.
        scale = 6.e-6/u[-1]**5
        rows.append(dict(degree=degree, c50_mm=float(scale*coeff[0, 3].real),
                         c56_abs_mm=float(scale*abs(coeff[6, 0]))))
    return rows


def _energy_error(meta, radial, *, decompose=False):
    """Evaluate the +x reference and, for a multipole, a full independent ring."""
    from scipy.interpolate import CubicSpline
    cal = meta["projection"]["calibration"]
    imaging = meta["mode"] == "imaging"
    angular = imaging and cal.get("branch") == BRANCH
    u = np.sin(.03)
    series = []
    ring = None
    for i, channel in enumerate(meta["transfer"]["channels"]):
        key = f"group_{i}_"
        angle = radial[key+"u_rad"]
        if u > angle[-1]:
            raise ValueError("The camera pupil clips the 30 mrad reference")
        xy = radial[key+"x_mm"] + 1j*radial[key+"y_mm"]
        hit = CubicSpline(angle, xy)(u)*np.exp(-1j*cal["rotation_rad"])
        error = (hit*1.e6/cal["a"] if imaging else
                 (hit*np.sign(cal["b_mm"])-u*cal["target"])*1000.)
        row = dict(energy_eV=channel["energy_eV"], current_fraction=channel["fraction"],
                   radial=float(error.real), tangential=float(error.imag), magnitude=float(abs(error)))
        if angular:
            index, = np.flatnonzero(radial[key+"held_u_rad"] == u)
            phi = radial[key+"held_phi_rad"]
            hits = object_vectors(radial[key+"held_xy_mm"][index], phi, cal)
            row.update(azimuth_count=len(phi), azimuth_rms=float(np.sqrt(np.mean(abs(hits)**2))),
                       azimuth_max=float(abs(hits).max()))
            if decompose:
                if not np.allclose(np.diff(phi), 2.*np.pi/len(phi), rtol=0., atol=1.e-12):
                    raise ValueError("The angular comparison requires equally spaced azimuths")
                if ring is None:
                    azimuth = phi
                    ring = np.zeros_like(phi)
                if not np.array_equal(azimuth, phi):
                    raise ValueError("Angular samples differ across energy groups")
                ring += channel["fraction"]*abs(hits)**2
                row.update(harmonics=_harmonics(hits), fifth_order=_fifth_order(cal, radial, key))
        series.append(row)

    def rms(name):
        return float(np.sqrt(sum(row["current_fraction"]*row[name]**2 for row in series)))

    result = dict(physical_angle_mrad=30., metric="object_nm" if imaging else "detector_um",
                  samples=series, current_weighted_rms=rms("magnitude"))
    if angular:
        result.update(current_azimuth_weighted_rms=rms("azimuth_rms"),
                      azimuth_max=max(row["azimuth_max"] for row in series))
        if decompose:
            result["ring"] = dict(azimuth_deg=np.degrees(azimuth).tolist(),
                                  current_weighted_rms_nm=np.sqrt(ring).tolist())
            result["current_weighted_harmonic_rms_nm"] = {
                m: float(np.sqrt(sum(r["current_fraction"]*r["harmonics"][m]["vector_rms_nm"]**2
                                     for r in series))) for m in ("3", "6")}
    return result


def _summary(frame, meta):
    cal = meta["projection"]["calibration"]
    sensor = meta["projection"]["geometry"]
    channels = meta["transfer"]["channels"]
    y, x = np.nonzero(frame)
    radii = np.hypot(y+.5-len(frame)/2, x+.5-len(frame)/2)*sensor["pitch_um"]*.001
    order = np.argsort(radii)
    counts = np.cumsum(frame[y, x][order])
    if not len(counts):
        raise ValueError("No measured centroids in an empty exposure")
    r50, r95 = radii[order][np.searchsorted(counts, np.array([.5, .95])*counts[-1])]
    row = dict(branch=cal.get("branch", "baseline"), counts=meta["counts"],
               projected_images_mm=[c["z_mm"] for c in cal["intermediate_planes"]["images"]],
               objective_um=meta["objective_um"], pupil_mrad=[c["transfer"]["pupil_mrad"] for c in channels],
               r50_mm=float(r50), r95_mm=float(r95), peak_pixel_hits=int(frame.max()),
               occupied_pixels=len(x), expected_hits=meta["stats"]["expected"]["detected"],
               recorded_tiff_sha256=meta["files"]["camera.tif"])
    if meta["mode"] == "imaging":
        step = meta["transfer"]["object_pixel_nm"]
        row.update(magnification=cal["magnification"], object_pixel_nm=step, nyquist_period_nm=2.*step)
    else:
        row.update(camera_length_mm=cal["camera_length_mm"],
                   axial_reciprocal_pixel_nm_inv=meta["transfer"]["reciprocal_pixel_nm_inv"])
    return row


def compare(profile, illumination, before, after):
    trial, rays = trial_trace(illumination, profile)
    config = trial["illumination"]
    if (config["mode"] != "nano_probe" or config["geometry"] != "split_return"
            or config["foil_diameter_um"] != 100. or trial["emitted"] != 100000):
        raise ValueError("Require the 100,000-launch Normal B trial with 100 µm C2")
    current = float(rays["current_uA"].sum()*1.e6)
    report = dict(schema="temsim-normal-b-camera-comparison-v1", emitted=trial["emitted"],
                  specimen_rays=trial["sample"], current_pA=current, source_sha256=trial["landings_sha256"],
                  scope="Simulated counts for one convergent probe position. Radii enclose recorded pixel "
                        "centres about the camera axis. Pixel sampling bounds real-space resolution. "
                        "Overlapping diffraction disks preclude isolated reflection integration.")
    common = None
    original = None
    for mode, target, planes in (("imaging", 100000., 4), ("diffraction", 50., 3)):
        pair = report[mode] = {}
        for label, root in (("before", before), ("after", after)):
            frame, meta = load_camera(root/mode, profile, repeat_draw=True)
            cal = meta["projection"]["calibration"]
            branch = _branch(meta)
            if original is None:
                original = branch
                if original in (1, 2, 3):
                    report["schema"] = f"temsim-normal-b-camera-comparison-v{original+1}"
                    report["scope"] += (" The central four pixels span 0.56 nm per side at 100,000x."
                                        " Pixels outside 1 nm are classified by their centres."
                                        " The 30 mrad pencil uses the nominal rotation and scale at fixed"
                                        " currents. Its RMS covers three energy nodes at one angle.")
                    if original in (2, 3):
                        report["scope"] += (" The multipole imaging check additionally covers a full"
                                            " ring at 30 mrad for each energy. The angular check gives"
                                            " the worst gradient errors across the energy groups.")
                    if original == 3:
                        report["scope"] += (" Projected image positions are paraxial specimen conjugates."
                                            " Beam waists require a separate finite-ray measurement."
                                            " Harmonic amplitudes come from independent rays on the"
                                            " 30 mrad ring. Fifth-order coefficients describe displacements"
                                            " of the full imaging column in powers of sin(angle), fitted"
                                            " across the transmitted pupil at each beam energy. Wave"
                                            " degree 14 is nominal. Degrees 12 and 16 test sensitivity.")
            expected_planes = 5 if branch >= 3 and mode == "diffraction" else planes
            if (original not in (0, 1, 2, 3) or branch != original + int(label == "after")
                    or (branch > 0 and len(cal["intermediate_planes"]["images"]) != expected_planes)):
                raise ValueError("Require successive projector calibrations and matched image counts")
            fields = {k: meta[k] for k in ("source_density", "specimen", "seed", "exposure_ms",
                                            "exit_wave_sha256", "current_pa", "underfocus_nm")}
            if common is None:
                common = fields
                report.update(exit_wave_sha256=meta["exit_wave_sha256"], seed=meta["seed"],
                              exposure_ms=meta["exposure_ms"], incident=meta["counts"]["incident"],
                              thickness_nm=meta["thickness_nm"],
                              column_separation_nm=meta["specimen"]["column_separation_nm"])
            if (not meta["convergent"] or meta["mode"] != mode or meta["target"] != target
                    or common != fields or meta["projection"]["incident_sha256"] != trial["field_sha256"]
                    or meta["current_pa"] != current or meta["source_sha256"] != report["source_sha256"]
                    or meta["source_density"]["rays"] != trial["sample"]
                    or meta["counts"]["incident"] != report["incident"]
                    or any(c["transfer"]["pupil_mrad"] <= c["sampled_edge_mrad"]
                           for c in meta["transfer"]["channels"])):
                raise ValueError("Source, dose, exit wave, pupil or camera target changed")
            if label == "after" and meta["objective_um"] != pair["before"]["objective_um"]:
                raise ValueError("Unmatched objective apertures")
            pair[label] = _summary(frame, meta)
            if original == 3:
                sensor = meta["projection"]["geometry"]
                pair[label].update(insert_revision=cal["image_corrector"].get("revision", "original"),
                                   detector_z_mm=sensor["detector_z_mm"], pitch_um=sensor["pitch_um"],
                                   pixels=sensor["pixels"])
                if label == "after" and any(pair[label][k] != pair["before"][k]
                                            for k in ("detector_z_mm", "pitch_um", "pixels")):
                    raise ValueError("Camera position or sampling changed")
            if original in (1, 2, 3):
                pair[label].update(_pixel_metrics(frame, meta))
                with np.load(root/mode/"transfer.npz", allow_pickle=False) as radial:
                    pair[label]["energy_error"] = _energy_error(meta, radial, decompose=original == 3)
    return report


def comparison_figure(report):
    """Show the measured ring separately from the fitted fifth-order terms."""
    from matplotlib.figure import Figure
    if report["schema"] != "temsim-normal-b-camera-comparison-v4":
        raise ValueError("Comparison plots require both distributed correctors")
    ink, note = "#102237", "#435b70"
    fig = Figure(figsize=(12.5, 7.6), facecolor="white")
    fig.text(.047, .928, "Projection error at 100,000×", fontsize=19, weight="bold", color=ink)
    fig.text(.047, .873, "Normal B   ·   Three transmitted energy groups   ·   Fixed camera plane",
             fontsize=11, color=note)
    ring = fig.add_axes([.09, .56, .52, .21])
    modes = fig.add_axes([.705, .56, .25, .21])
    fifth = fig.add_axes([.09, .185, .37, .215])
    six = fig.add_axes([.58, .185, .375, .215])
    for i, (name, label, colour) in enumerate((("before", "Original insert", "#a75b31"),
                                               ("after", "Revised insert", "#007969"))):
        data = report["imaging"][name]["energy_error"]
        measured = data["ring"]
        ring.plot(measured["azimuth_deg"], np.array(measured["current_weighted_rms_nm"])*1000.,
                  "o-", lw=1.6, ms=4, color=colour, label=label)
        values = [1000.*data["current_weighted_harmonic_rms_nm"][m] for m in ("3", "6")]
        bars = modes.bar(np.array([0., 1.])+(i-.5)*.31, values, width=.275, color=colour)
        modes.bar_label(bars, fmt="%.2f", color=colour, fontsize=9, padding=3)
        offset = np.array([row["energy_eV"]-300000. for row in data["samples"]])
        groups = np.arange(len(offset))
        x = groups+(i-.5)*.13
        for ax, key in ((fifth, "c50_mm"), (six, "c56_abs_mm")):
            values = np.array([[v[key] for v in row["fifth_order"]] for row in data["samples"]])
            ax.vlines(x, values.min(axis=1), values.max(axis=1), color=colour, lw=1.2)
            ax.scatter(x, values[:, 1], s=28., color=colour)
            for x0, y0 in zip(x, values[:, 1], strict=True):
                offset_pt = 12 if (i == 0) == (ax is fifth) else -14
                ax.annotate(f"{y0:.5f}", (x0, y0), xytext=(0, offset_pt), textcoords="offset points",
                            ha="center", va="center", fontsize=9, color=colour)
    ring.set(xlabel="Azimuth  (°)", ylabel="RMS  (pm)", xlim=(0., 360.), xticks=np.arange(0., 361., 60.))
    modes.set(xticks=[0., 1.], xticklabels=["m = 3", "m = 6"], ylabel="RMS  (pm)")
    modes.margins(y=.23)
    for chart, title in ((ring, "30 mrad   /   object-space displacement"),
                         (modes, "30 mrad   /   harmonics"),
                         (fifth, "Round fifth order   /   C₅₀"),
                         (six, "Sixfold fifth order   /   |C₅₆|")):
        chart.set_title(title, loc="left", fontsize=12, color=ink, pad=10)
        chart.spines[["top", "right"]].set_visible(False)
        chart.tick_params(colors=note, labelsize=9)
        chart.grid(alpha=.22, axis="y")
        chart.set_axisbelow(True)
    for chart in (fifth, six):
        chart.set(xlabel="Energy above 300 keV  (eV)", ylabel="Coefficient  (mm)",
                  xticks=groups, xticklabels=[f"{e:.3f}" for e in offset])
        chart.margins(x=.13, y=.18)
    fig.legend(*ring.get_legend_handles_labels(), frameon=False, ncols=2,
               bbox_to_anchor=(.964, .97), loc="upper right", fontsize=11)
    fig.text(.047, .044, "Top   ·   Independent rays weighted by current.    Bottom   ·   Full-pupil wave fit."
             " Dots show degree 14. Lines span degrees 12, 14 and 16.", fontsize=10, color=note)
    return fig


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--angular-figure", type=Path, help="Compare the two distributed imaging pupils")
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    for key in ("illumination", "before", "after"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare(load_profile(args.profile), args.illumination, args.before, args.after)
    if args.angular_figure is not None:
        comparison_figure(report).savefig(args.angular_figure, dpi=165)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for mode in ("imaging", "diffraction"):
        print(mode, {key: row["counts"]["detected"] for key, row in report[mode].items()})


if __name__ == "__main__":
    main()
