"""Trace a B Nanoprobe Normal or TEM Microprobe imaging series from tip to camera."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from temsim.fem import normal_default
from temsim.fem.camera_adapter import DPA, validate_adapter
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import project_bundle, save_projection, trial_trace
from temsim.fem.projector_turns import TURNED
from temsim.fem.projector_zoom import MULTIPOLES, PROJECTORS, ROUND, TARGETS, readout
from temsim.fem.resources import limit_worker
from temsim.fem.sa_mount import validate_mount
from temsim.fem.sa_plane import validate_sa

if __package__:
    from .illumination import run_dual_gap, run_micro_b
    from .whole_ray_diagram import capture
else:
    from illumination import run_dual_gap, run_micro_b
    from whole_ray_diagram import capture


def arrival_record(report, rays, receipt, paths):
    """Reconcile the actual camera hits with unsorted input identities and absolute weights."""
    survey = receipt["zoom_survey"]
    emitted = rays["ray_ids"]
    upstream = np.argsort(emitted)
    order = np.argsort(paths["all_ids"])
    weights = paths["current_uA"][order]
    if (receipt["incident_landings_sha256"] != report["landings_sha256"]
            or receipt["incident_sha256"] != report["field_sha256"]
            or not np.array_equal(emitted[upstream], paths["all_ids"][order])
            or len(np.unique(emitted)) != report["sample"]
            or not np.array_equal(weights, rays["current_uA"][upstream])
            or not np.isfinite(weights).all() or (weights < 0.).any()):
        raise ValueError("Camera continuation changed specimen identities or currents")
    end = paths["final_mm"][order]
    hits = paths["all_hit"][order]
    stop = paths["all_stop_index"][order]
    g = receipt["geometry"]
    if (g["detector"] != "camera" or hits.dtype != np.bool_ or np.any(stop >= len(g["stops"]))
            or not np.isfinite(end[stop == -1]).all()
            or not np.array_equal(hits, (stop == -1) & (np.abs(end) <= g["outer_mm"]).all(axis=1))):
        raise ValueError("Recorded hits disagree with the active camera")
    masks = dict(detector=hits, blocked=stop >= 0, missed=(stop == -1) & ~hits, turned=stop == TURNED)
    if not np.all(sum(masks.values(), np.zeros_like(stop, dtype=int)) == 1):
        raise ValueError("Unaccounted camera trajectory")
    losses = []
    groups = {k: np.zeros_like(hits) for k in ("liner", "dpa", "other_stop")}
    for i in np.unique(stop[stop >= 0]):
        element = g["stops"][i]
        mask = stop == i
        key = element["key"]
        group = "liner" if key in ("grounded_liner", "camera_adapter") else "dpa" if key == DPA else "other_stop"
        groups[group] |= mask
        losses.append(f"{element['key']} [{element['start_mm']:g} mm] {mask.sum()} rays")
    row = dict(target=survey["target"], illumination_mode=survey["illumination_mode"],
               emitted=report["emitted"], gun_exit=report["gun_exit"], C2=report["C2_transmitted"],
               specimen=report["sample"], specimen_pA=report["sample_nA"]*1.e3)
    for key, mask in masks.items():
        count, current = int(mask.sum()), float(weights[mask].sum()*1.e6)
        if (receipt["detector_rays" if key == "detector" else key] != count
                or not np.isclose(receipt[key+"_pA"], current, rtol=1.e-10, atol=1.e-10)):
            raise ValueError(f"Wrong {key} count or current")
        row[key], row[key+"_pA"] = count, current
    for key, mask in groups.items():
        row[key], row[key+"_pA"] = int(mask.sum()), float(weights[mask].sum()*1.e6)
    radius_um = np.linalg.norm(rays["end"][upstream, :2], axis=1)*1.e6
    inside = radius_um <= survey["clear_diameter_um"]/2.
    row.update(inside_clear=int(inside.sum()), inside_clear_hits=int((inside & hits).sum()),
               inside_clear_blocked=int((inside & masks["blocked"]).sum()),
               min_blocked_radius_um=(float(radius_um[masks["blocked"]].min()) if masks["blocked"].any() else None))
    # Keep the nominal scale, rotation and optical axis. Refitting to the surviving
    # particles would hide distortion and falsely improve a clipped high-mag field.
    m = survey["target"]
    phase = np.deg2rad(survey["target_rotation_deg"])
    x, y = rays["end"][upstream, :2][hits].T
    u, v = end[hits].T
    offset = np.abs((u+1j*v)*np.exp(-1j*phase)/m - (x+1j*y)*1.e3)*1.e6
    rms = np.sqrt(np.average(offset**2, weights=weights[hits])) if row["detector_pA"] > 0. else None
    return dict(row, stops=" | ".join(losses), hit_weighted_rms_nm=rms)


def export_arrivals(out, rows):
    with (out / "arrivals.csv").open("w", encoding="utf-8", newline="") as stream:
        table = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        table.writeheader()
        table.writerows(rows)


def export_series(out, projections):
    """Write physical gains and the finite-field sample grid, including failed rings."""
    summary, rings = [], []
    source = None
    mode = None
    for receipt in projections:
        cal = receipt["calibration"]
        aim = cal["target"]
        field = receipt["zoom_survey"]
        illumination = field["illumination_mode"]
        zoom = readout(cal, receipt["validation"], illumination_mode=illumination)
        if (illumination not in (normal_default.MODE, "micro_probe") or mode not in (None, illumination)
                or receipt.get("illumination_mode") != illumination):
            raise ValueError("Use a single B illumination mode per imaging series")
        mode = illumination
        nano = mode == normal_default.MODE
        tilt = 30. if nano else receipt.get("illumination_alpha95_mrad")
        if tilt is None or tilt != field["survey_cone_mrad"]:
            raise ValueError("The survey cone differs from the beam used for this series")
        source = source or receipt["incident_landings_sha256"]
        images = cal["intermediate_planes"]["images"]
        if (receipt["incident_landings_sha256"] != source or len(images) != 4
                or zoom != cal["zoom"] or field["target"] != aim
                or field["rotation_deg"] != zoom["rotation_deg"]):
            raise ValueError("Disconnected or inconsistent imaging series")
        validate_adapter(receipt)
        validate_mount(receipt)
        validate_sa(cal, receipt["geometry"]["planes_mm"])
        sa = cal["sa_plane"]
        foil = next((s for s in receipt["geometry"]["stops"] if s["key"] == "selected_area_aperture"), None)
        row = dict(band=zoom["band"], target=aim, illumination_mode=mode,
                   illumination_alpha95_mrad=receipt.get("illumination_alpha95_mrad"),
                   survey_cone_mrad=tilt, clear_diameter_um=field["clear_diameter_um"],
                   sa_aperture_um=2000.*foil["radius_mm"] if foil else None,
                   adapter_inner_radius_mm=receipt["camera_adapter"]["inner_radius_mm"],
                   dpa_radius_mm=next((s["radius_mm"] for s in receipt["geometry"]["stops"]
                                       if s["key"] == DPA), None),
                   sa_plane_z_mm=sa["aperture_z_mm"], sa_image_z_mm=sa["image_z_mm"],
                   sa_magnification=sa["magnification"], sa_pencil_error_nm=sa["pencil_error_mm"]*1.e6,
                   post_crossovers=receipt["post_crossovers"]["count"])
        for key in ("magnification", "min_magnification", "rotation_deg", "angle_error_deg",
                    "effective_diameter_um", "transmitted_diameter_um", "max_radial_error",
                    "max_angle_error_deg", "chief_rays"):
            row[key] = field[key]
        measured = field["survey_cone"] or {}
        row.update(survey_cone_hits=measured.get("hits"), survey_cone_rays=measured.get("rays"),
                   survey_cone_max_offset_nm=measured.get("max_offset_nm"))
        cone = field.get("rim_cone") or {}
        row.update(rim_hits=cone.get("hits"), rim_rays=cone.get("rays"),
                   rim_max_offset_nm=cone.get("max_offset_nm"))
        row["clear_30mrad_diameter_um"] = field["clear_30mrad_diameter_um"] if nano else None
        normal = (field["normal_cone"] or {}) if nano else {}
        row.update(rim_30mrad_hits=normal.get("hits"), rim_30mrad_rays=normal.get("rays"),
                   rim_30mrad_max_offset_nm=normal.get("max_offset_nm"))
        for key in ("specimen_rays", "detector_rays", "blocked", "turned", "missed", "detector_pA"):
            row[key] = receipt[key]
        amps = {**cal["currents_a"], **cal["image_corrector"]["currents_a"]}
        row.update({key+"_A": amps[key] for key in ("OL", *ROUND, *PROJECTORS, *MULTIPOLES)})
        row["multipoles_enabled"] = zoom["multipoles_enabled"]
        previous = 1.
        for i, plane in enumerate([*images, {"z_mm": cal["detector_z_mm"], "a": cal["a"]}], 1):
            current = abs(plane["a"])
            row[f"image_{i}_z_mm"] = plane["z_mm"]
            row[f"gain_{i}"] = current / previous
            previous = current
        summary.append(row)
        for ring in field["rings"]:
            data = {k: v for k, v in ring.items() if k not in ("stops", "stop_details")}
            stops = " | ".join(f"{k} ({n})" for k, n in ring["stops"].items())
            rings.append(dict(target=aim, illumination_mode=mode, survey_cone_mrad=tilt, **data, stops=stops))
    for name, rows in (("series", summary), ("rings", rings)):
        with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
            table = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            table.writeheader()
            table.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the camera projections and screenshots")
    parser.add_argument("--targets", type=int, choices=TARGETS, nargs="+", default=list(TARGETS),
                        help="Imaging magnifications to run in order (default: all)")
    parser.add_argument("--sa-aperture-um", type=float, help="Insert a selected-area aperture of this diameter")
    parser.add_argument("--tem-b", action="store_true", help="Launch or require the parallel TEM B Microprobe")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--incident", type=Path, help="Continue a matching B launch, preserving its illumination")
    source.add_argument("--count", type=int, default=normal_default.COUNT,
                        help="Fresh tip launches, a multiple of 16 (default: %(default)s)")
    args = parser.parse_args(argv)
    if len(set(args.targets)) != len(args.targets):
        parser.error("Specify each target only once")
    if args.count < 16 or args.count % 16:
        parser.error("Use a positive multiple of 16 tip launches")
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    incident = args.incident
    if incident is None:
        incident = out / "illumination"
        launch = run_micro_b if args.tem_b else run_dual_gap
        launch(incident, default_fem_profile(), count=args.count)
    result, rays = trial_trace(incident, profile)
    if (not normal_default.matches_b_projector(result, profile)
            or args.tem_b and not normal_default.matches_tem_b(result, profile)):
        raise ValueError("The specimen arrivals do not match the requested B illumination")
    mode = result["illumination"]["mode"]
    # One process shares the FEM winding basis. Every setting still transports
    # all specimen arrivals using their own energies and absolute weights.
    folders, arrivals = [], []
    for target in args.targets:
        band = TARGETS[target]
        name = f"{band}-{target}x"
        print(f"Tracing {mode} {name} from {result['sample']:,} specimen arrivals", flush=True)
        receipt, arrays = project_bundle(profile, incident, "imaging", "camera", target=target,
                                         selected_area_um=args.sa_aperture_um)
        if (receipt["calibration"].get("zoom", {}).get("band") != band
                or receipt.get("zoom_survey", {}).get("illumination_mode") != mode):
            raise ValueError(f"Missing calibrated {mode} B imaging branch for {name}")
        arrivals.append(arrival_record(result, rays, receipt, arrays))
        save_projection(out / name, receipt, arrays)
        folders.append(out / name)
        capture(incident, out / name, out / (name + ".png"), imaging=True)
    export_series(out, (load_profile(path / "projection.json") for path in folders))
    export_arrivals(out, arrivals)


if __name__ == "__main__":
    main()
