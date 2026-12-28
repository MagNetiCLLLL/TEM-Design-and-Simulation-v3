"""Recount paired Normal B camera trials on the same Si [110] exit wave."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.tem_camera import load_camera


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
    for mode, target, planes in (("imaging", 100000., 4), ("diffraction", 50., 3)):
        pair = report[mode] = {}
        for label, root in (("before", before), ("after", after)):
            frame, meta = load_camera(root/mode, profile, repeat_draw=True)
            cal = meta["projection"]["calibration"]
            fields = {k: meta[k] for k in ("source_density", "specimen", "seed", "exposure_ms",
                                            "exit_wave_sha256", "current_pa", "underfocus_nm")}
            if common is None:
                common = fields
                report.update(exit_wave_sha256=meta["exit_wave_sha256"], seed=meta["seed"],
                              exposure_ms=meta["exposure_ms"], incident=meta["counts"]["incident"],
                              thickness_nm=meta["thickness_nm"],
                              column_separation_nm=meta["specimen"]["column_separation_nm"])
            if (not meta["convergent"] or meta["mode"] != mode or meta["target"] != target
                    or meta["baseline"] != (label == "before") or common != fields
                    or meta["current_pa"] != current or meta["source_sha256"] != report["source_sha256"]
                    or meta["source_density"]["rays"] != trial["sample"]
                    or meta["counts"]["incident"] != report["incident"]
                    or any(c["transfer"]["pupil_mrad"] <= c["sampled_edge_mrad"]
                           for c in meta["transfer"]["channels"])):
                raise ValueError("Source, dose, exit wave, pupil or camera target changed")
            if label == "before":
                if "branch" in cal:
                    raise ValueError("Expected the baseline calibration")
            elif (cal.get("branch") != "normal-b-projection-v1"
                    or len(cal["intermediate_planes"]["images"]) != planes
                    or meta["objective_um"] != pair["before"]["objective_um"]):
                raise ValueError("Unexpected projector branch, image count or aperture")
            pair[label] = _summary(frame, meta)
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
