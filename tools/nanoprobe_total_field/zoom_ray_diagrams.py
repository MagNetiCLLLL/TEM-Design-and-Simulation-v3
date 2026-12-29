"""Trace a Normal B imaging series and capture each full tip-to-camera FEM page."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

from temsim.fem import normal_default
from temsim.fem.camera_adapter import validate_adapter
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import project_bundle, save_projection
from temsim.fem.projector_zoom import PROJECTORS, ROUND, TARGETS, readout
from temsim.fem.resources import limit_worker
from temsim.fem.sa_mount import validate_mount
from temsim.fem.sa_plane import validate_sa

if __package__:
    from .illumination import run_dual_gap
    from .whole_ray_diagram import capture
else:
    from illumination import run_dual_gap
    from whole_ray_diagram import capture


def export_series(out, projections):
    """Write physical gains and the finite-field sample grid, including failed rings."""
    summary, rings = [], []
    source = None
    for receipt in projections:
        cal = receipt["calibration"]
        aim = cal["target"]
        zoom = readout(cal, receipt["validation"])
        field = receipt["zoom_survey"]
        source = source or receipt["incident_landings_sha256"]
        images = cal["intermediate_planes"]["images"]
        if (receipt["incident_landings_sha256"] != source or len(images) != 4
                or zoom != cal["zoom"] or field["target"] != aim
                or field["rotation_deg"] != zoom["rotation_deg"]):
            raise ValueError("Disconnected or inconsistent imaging series")
        validate_adapter(receipt)
        validate_mount(receipt)
        if zoom["band"] == "SA":
            validate_sa(cal, receipt["geometry"]["planes_mm"])
        sa = cal.get("sa_plane", {})
        foil = next((s for s in receipt["geometry"]["stops"] if s["key"] == "selected_area_aperture"), None)
        row = dict(band=zoom["band"], target=aim,
                   sa_aperture_um=2000.*foil["radius_mm"] if foil else None,
                   adapter_inner_radius_mm=receipt["camera_adapter"]["inner_radius_mm"],
                   sa_plane_z_mm=sa.get("aperture_z_mm"), sa_image_z_mm=sa.get("image_z_mm"),
                   sa_magnification=sa.get("magnification"),
                   sa_pencil_error_nm=sa["pencil_error_mm"]*1.e6 if sa else None,
                   post_crossovers=receipt["post_crossovers"]["count"])
        for key in ("magnification", "min_magnification", "rotation_deg", "angle_error_deg",
                    "effective_diameter_um", "transmitted_diameter_um", "clear_30mrad_diameter_um", "max_radial_error",
                    "max_angle_error_deg", "chief_rays"):
            row[key] = field[key]
        cone = field["rim_cone"] or {}
        row.update(rim_hits=cone.get("hits"), rim_rays=cone.get("rays"),
                   rim_max_offset_nm=cone.get("max_offset_nm"))
        normal = field["normal_cone"] or {}
        row.update(rim_30mrad_hits=normal.get("hits"), rim_30mrad_rays=normal.get("rays"),
                   rim_30mrad_max_offset_nm=normal.get("max_offset_nm"))
        for key in ("specimen_rays", "detector_rays", "blocked", "turned", "missed", "detector_pA"):
            row[key] = receipt[key]
        amps = {**cal["currents_a"], **cal["image_corrector"]["currents_a"]}
        row.update({key+"_A": amps[key] for key in ("OL", *ROUND, *PROJECTORS)})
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
            rings.append(dict(target=aim, **data, stops=stops))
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
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--incident", type=Path, help="Continue a matching Normal B run at the specimen")
    source.add_argument("--count", type=int, default=normal_default.COUNT,
                        help="Fresh tip launches, a multiple of 16 (default: %(default)s)")
    args = parser.parse_args(argv)
    if len(set(args.targets)) != len(args.targets):
        parser.error("Specify each target only once")
    if args.sa_aperture_um is not None and any(TARGETS[m] == "LM" for m in args.targets):
        parser.error("The selected-area slide does not reach the LM first image. Choose non-LM targets.")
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
        run_dual_gap(incident, default_fem_profile(), count=args.count)
    result = load_profile(incident / "result.json")
    if (result["illumination"]["geometry"] != normal_default.DUAL_GAP
            or not normal_default.matches_relay(result, profile)):
        raise ValueError("The selected trace requires the installed dual-gap Normal B relay")
    # One process shares the FEM winding basis. Every setting still transports
    # all specimen arrivals using their own energies and absolute weights.
    folders = []
    for target in args.targets:
        band = TARGETS[target]
        name = f"{band}-{target}x"
        print(f"Tracing {name} from {result['sample']:,} specimen arrivals", flush=True)
        receipt, arrays = project_bundle(profile, incident, "imaging", "camera", target=target,
                                         selected_area_um=args.sa_aperture_um)
        if receipt["calibration"].get("zoom", {}).get("band") != band:
            raise ValueError(f"Missing calibrated Normal B imaging branch for {name}")
        save_projection(out / name, receipt, arrays)
        folders.append(out / name)
        capture(incident, out / name, out / (name + ".png"), imaging=True)
    export_series(out, (load_profile(path / "projection.json") for path in folders))


if __name__ == "__main__":
    main()
