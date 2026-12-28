"""Recount paired Normal B camera trials on the same Si [110] exit wave."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.tem_angular import BRANCH, object_vectors
from temsim.fem.tem_camera import load_camera


def _branch(meta):
    """Identify either generation of prior measurements and reject mixed branch flags."""
    name = meta["projection"]["calibration"].get("branch")
    value = {None: 0, "normal-b-projection-v1": 1, "normal-b-projection-v2": 2,
             "normal-b-projection-v3": 3}.get(name)
    if (value is None or meta["baseline"] != (value == 0)
            or (meta.get("previous", False) and value != 1)
            or (meta.get("equivalent", False) and value != 2)):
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


def _energy_error(meta, radial):
    """Evaluate the +x reference and, for a multipole, a full independent ring."""
    from scipy.interpolate import CubicSpline
    cal = meta["projection"]["calibration"]
    imaging = meta["mode"] == "imaging"
    angular = imaging and cal.get("branch") == BRANCH
    u = np.sin(.03)
    series = []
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
        series.append(row)

    def rms(name):
        return float(np.sqrt(sum(row["current_fraction"]*row[name]**2 for row in series)))

    result = dict(physical_angle_mrad=30., metric="object_nm" if imaging else "detector_um",
                  samples=series, current_weighted_rms=rms("magnitude"))
    if angular:
        result.update(current_azimuth_weighted_rms=rms("azimuth_rms"),
                      azimuth_max=max(row["azimuth_max"] for row in series))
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
                if original in (1, 2):
                    report["schema"] = f"temsim-normal-b-camera-comparison-v{original+1}"
                    report["scope"] += (" The central four pixels span 0.56 nm per side at 100,000x."
                                        " Pixels outside 1 nm are classified by their centres."
                                        " The 30 mrad pencil uses the nominal rotation and scale at fixed"
                                        " currents. Its RMS covers three energy nodes at one angle.")
                    if original == 2:
                        report["scope"] += (" The multipole imaging check additionally covers a full"
                                            " ring at 30 mrad for each energy. The angular check gives"
                                            " the worst gradient errors across the energy groups.")
            expected_planes = 5 if branch == 3 and mode == "diffraction" else planes
            if (original not in (0, 1, 2) or branch != original + int(label == "after")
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
            if original in (1, 2):
                pair[label].update(_pixel_metrics(frame, meta))
                with np.load(root/mode/"transfer.npz", allow_pickle=False) as radial:
                    pair[label]["energy_error"] = _energy_error(meta, radial)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    for key in ("illumination", "before", "after"):
        parser.add_argument("--"+key, type=Path, required=True)
    args = parser.parse_args(argv)
    report = compare(load_profile(args.profile), args.illumination, args.before, args.after)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    for mode in ("imaging", "diffraction"):
        print(mode, {key: row["counts"]["detected"] for key, row in report[mode].items()})


if __name__ == "__main__":
    main()
