"""Replay a single TEM Microprobe launch through both calibrated projector series."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem.diffraction_zoom import LENGTHS, nearest, validate_diffraction
from temsim.fem.normal_default import matches_tem_b
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import project_bundle, save_projection, trial_trace
from temsim.fem.projector_zoom import PROJECTORS, ROUND, TARGETS
from temsim.fem.projector_turns import TURNED
from temsim.fem.ray_paths import load_illumination_paths
from temsim.fem.resources import limit_worker
from temsim.gui.projector_controls import load_projection
from .illumination import run_micro_b
from .whole_ray_diagram import capture
from .zoom_ray_diagrams import arrival_record, export_arrivals, export_series


def series():
    for target, band in TARGETS.items():
        yield f"{band}-{target}x", "imaging", "camera", target
    for length in LENGTHS:
        yield f"DP-{length}mm", "diffraction", "camera", length
    yield "screen-50mm", "diffraction", "flu_screen", 50


def _write(path, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        output = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        output.writeheader()
        output.writerows(rows)


def census(rays, record, arrays):
    """Score raw receiver positions against every ID and weight, independent of the GUI subset."""
    g = record["geometry"]
    parent = np.argsort(rays["ray_ids"])
    dst = np.argsort(arrays["all_ids"])
    weights = arrays["current_uA"][dst]
    if (len(np.unique(rays["ray_ids"])) != len(parent)
            or not np.array_equal(rays["ray_ids"][parent], arrays["all_ids"][dst])
            or not np.array_equal(rays["current_uA"][parent], weights)
            or not np.isfinite(weights).all() or np.any(weights < 0.)):
        raise ValueError("Lost specimen identity or current during projection")
    x, y = arrays["final_mm"][dst].T
    if g["detector"] == "camera":
        active = np.maximum(abs(x), abs(y)) <= g["outer_mm"]
    else:
        radius = np.hypot(x, y)
        active = (radius >= g["inner_mm"]) & (radius <= g["outer_mm"])
    stop = arrays["all_stop_index"][dst]
    good = stop == -1
    if (arrays["all_hit"].dtype != np.bool_ or not np.isfinite(x[good]+y[good]).all()
            or not np.array_equal(arrays["all_hit"][dst], active & good)
            or np.any(stop >= len(g["stops"]))):
        raise ValueError("Receiver counts do not match the recorded active area")
    masks = dict(detector=good & active, missed=good & ~active, blocked=stop >= 0, turned=stop == TURNED)
    if not np.all(sum(masks.values()) == 1):
        raise ValueError("Unclassified arrival")
    row = {}
    for key, mask in masks.items():
        count = int(mask.sum())
        current = float(weights[mask].sum()*1.e6)
        if (record["detector_rays" if key == "detector" else key] != count
                or not np.isclose(record[key+"_pA"], current, rtol=1.e-10, atol=1.e-10)):
            raise ValueError(f"Inconsistent {key} count or weighted current")
        row[key], row[key+"_pA"] = count, current
    return row


def _actual(cal):
    stage = cal["image_corrector"]
    return np.array([value for group in (stage["currents_a"], cal["currents_a"], stage["cartridge_A"])
                     for _, value in sorted(group.items())])


def pairings(actual):
    """Verify the GUI choices against the post-refinement currents, including polarity."""
    rows = []
    for (mode, target), amps in actual.items():
        options = [(float(np.linalg.norm(amps-currents)), key)
                   for (other, key), currents in actual.items() if other != mode]
        match, nominal = nearest(mode, target)
        measured, closest = min(options)
        if closest != match:
            raise ValueError(f"Refined currents change the optimum at {mode} {target}")
        rows.append(dict(mode=mode, target=target, nearest=match, nominal_delta_A=nominal,
                         actual_delta_A=measured, next_best_A=sorted(options)[1][0]))
    return rows


def summarize(profile, incident, out, dest):
    """Reject stale overlays, unequal hardware, disconnected launches and wrong camera matches."""
    report, rays = trial_trace(incident, profile)
    if not matches_tem_b(report, profile):
        raise ValueError("A parallel B Microprobe is required")
    paths = load_illumination_paths(incident, report)
    images, rows, checks, angles, fields, actual = [], [], [], [], [], {}
    arrivals = []
    reference = None
    for name, mode, detector, target in series():
        folder = out/name
        data, display = load_projection(folder, profile, report, paths, mode, detector, target)
        cal = data["calibration"]
        stage = cal["image_corrector"]
        if (data["incident_landings_sha256"] != report["landings_sha256"]
                or data["incident_sha256"] != report["field_sha256"]
                or data["specimen_rays"] != report["sample"]
                or data["energy_source"] != "Individual specimen arrival energies"
                or display.z_mm[-1] != data["geometry"]["detector_z_mm"]):
            raise ValueError("This projection did not continue the selected beam")
        if detector == "camera":
            hardware = (data["geometry"], data["camera_adapter"], data["sa_mount"],
                        stage["z_mm"], stage["rotation_rad"], stage["joint_sha256"],
                        stage["local_sha256"], cal["currents_a"]["OL"])
            if reference is not None and reference != hardware:
                raise ValueError("Imaging and diffraction must share all physical stops and winding positions")
            reference = hardware
            actual[mode, target] = _actual(cal)
        if mode == "imaging":
            zoom = cal["zoom"]
            images.append(data)
            measured = data["zoom_survey"]["magnification"]
            diameter = data["zoom_survey"]["clear_diameter_um"]
            field = {}
        else:
            validate_diffraction(data)
            zoom = cal["diffraction_zoom"]
            measured, diameter = zoom["camera_length_mm"], None
            field = data["diffraction_survey"]
            for group in ("rings", "bundles"):
                for sample in field[group]:
                    fields.append(dict(name=name, group=group, **{k: sample.get(k) for k in (
                        "angle_mrad", "rays", "hits", "blocked", "turned", "missed", "transmitted",
                        "usable", "max_radial_error", "max_angle_error_deg", "peak_offset_mrad")}))
        sa = cal["sa_plane"]
        angles.append(zoom["rotation_deg"])
        with np.load(folder/"paths.npz", allow_pickle=False) as arrays:
            counts = census(rays, data, arrays)
            if mode == "imaging":
                arrivals.append(arrival_record(report, rays, data, dict(arrays)))
        intermediate = cal["intermediate_planes"]["images"]
        amps = stage["currents_a"] | cal["currents_a"]
        row = dict(name=name, mode=mode, receiver=detector, target=target, measured=measured,
                   rotation_deg=zoom["rotation_deg"], angle_error_deg=zoom["angle_error_deg"],
                   sa_z_mm=sa["aperture_z_mm"], first_image_mm=sa["image_z_mm"],
                   sa_pencil_error_nm=sa["pencil_error_mm"]*1.e6,
                   images=len(intermediate), image_z_mm=" | ".join(f"{p['z_mm']:.8f}" for p in intermediate),
                   rms_waists_mm=" | ".join(f"{p['z_mm']:.6f}" for p in data["post_crossovers"].get("waists", ())),
                   clear_diameter_um=diameter,
                   **{k: field.get(k) for k in ("sensor_limit_mrad", "transmitted_mrad", "usable_mrad", "clear_mrad",
                                                "max_radial_error", "max_angle_error_deg")},
                   emitted=report["emitted"], specimen=report["sample"], **counts,
                   **{k+"_A": amps[k] for k in ROUND+PROJECTORS},
                   **{k+"_A": v for k, v in sorted(stage["cartridge_A"].items())})
        rows.append(row)
        checks.append(dict(name=name, path_sha256=data["path_sha256"], display_ids=len(display.source_ids),
                           png_sha256=hashlib.sha256((out/(name+".png")).read_bytes()).hexdigest()))
    dest.mkdir(parents=True, exist_ok=True)
    _write(dest/"matches.csv", pairings(actual))
    _write(dest/"measurements.csv", rows)
    _write(dest/"angles.csv", fields)
    export_series(dest, images)
    export_arrivals(dest, arrivals)
    proof = {k: report[k] for k in ("emitted", "gun_exit", "C2_transmitted", "sample", "sample_nA",
                                    "source_sampling", "landings_sha256", "paths_sha256", "field_sha256")}
    proof.update(alpha95_mrad=report["geometric_probe"]["alpha95_mrad"],
                 diameter95_nm=report["geometric_probe"]["d95_nm"],
                 geometry=reference[0], adapter=reference[1], sa_mount=reference[2],
                 insert_angles_rad=reference[4], joint_sha256=reference[5], main_ol_A=reference[7],
                 rotation_span_deg=float(np.ptp(angles)), results=checks)
    (dest/"run.json").write_text(json.dumps(proof, indent=2, allow_nan=False)+"\n",
                                 encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--incident", type=Path, help="Existing matching Microprobe launch for this study")
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    incident = args.incident or out/"illumination"
    if args.incident is None:
        run_micro_b(incident, default_fem_profile(), count=100000)
    report, rays = trial_trace(incident, profile)
    if not matches_tem_b(report, profile):
        parser.error("Use a parallel B Microprobe launch")
    for name, mode, detector, target in series():
        print(name, flush=True)
        record, arrays = project_bundle(profile, incident, mode, detector, target=target)
        census(rays, record, arrays)
        save_projection(out/name, record, arrays)
        capture(incident, out/name, out/(name+".png"), imaging=mode == "imaging",
                diffraction_camera=mode == "diffraction" and detector == "camera")
    summarize(profile, incident, out, out)


if __name__ == "__main__":
    main()
