"""Compare current-weighted camera diameters from two sets of Ideal Coil GUI runs.

For each --baseline and --current, give four check_editor_batch_gui directories
in any order or one parent with rni, rnd, rmi, rmd subdirectories. An optional
gradient.json from coil_gradient_audit --replay-all provides a separate bound
at the DPA aperture. The display paths never enter the diameter calculation.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim import input_io
from temsim.editor_batch_gun import restore_job
from temsim.editor_single_ray import _landmarks
from temsim.physics.recording_clipping import _hit_mask
from tools.nanoprobe_total_field.check_editor_batch_gui import specimen_metrics
from tools.nanoprobe_total_field.coil_gradient_audit import DIAMETERS, KEYS, diameters, verified_mesh


DPA = "projection_chamber_dpa_aperture"
CASES = ("nano-imaging", "nano-diffraction", "micro-imaging", "micro-diffraction")


def camera_result(rows, summary, camera, emitted_ua):
    """Use the original source fractions for current, the received cohort for size."""
    w, terminal = rows["weight"], rows["terminal_mm"]
    hit = rows["component"] == camera.key
    incident = np.isfinite(rows["sample"][:, 0])
    if (not np.isfinite(w).all() or np.any(w < 0.) or not np.isclose(w.sum(), 1., rtol=1.e-12, atol=0.)
            or not np.isfinite(emitted_ua) or emitted_ua <= 0.):
        raise ValueError("Invalid emitted current or source weights")
    if (terminal.shape != (summary["count"], 3) or np.any(hit & ~incident)
            or summary["detectors"] != {camera.key: int(hit.sum())} or not hit.any()):
        raise ValueError("Expected a nonempty camera cohort drawn from the specimen arrivals")
    x, y, z = terminal[hit].T
    if (not np.isfinite(terminal[hit]).all() or np.any(abs(z-camera.z_mm) > 1.e-7)
            or not _hit_mask(camera, x, y).all()):
        raise ValueError("Camera terminal outside the active receiver")
    currents = emitted_ua*np.array([w[incident].sum(), w[hit].sum()])
    measured = [summary["specimen_current_pa"], summary["detector_current_pa"][camera.key]]
    if not np.allclose(currents*1.e6, measured, atol=1.e-6, rtol=1.e-12):
        raise ValueError("Specimen or detector current disagrees with source weights")
    return dict(emitted=summary["count"], specimen=int(incident.sum()), camera=int(hit.sum()),
                emitted_ua=emitted_ua, specimen_ua=float(currents[0]), camera_ua=float(currents[1]),
                **diameters(terminal[hit, :2], w[hit]))


def dpa_envelope(audit, summary, aperture, thickness_mm, camera_ids):
    """Maximum sampled envelope about the aperture axis among camera survivors."""
    if (any(audit[k] != summary[k] for k in ("mesh", "request_sha256", "electrons_sha256", "illumination"))
            or audit["projection"] != summary["mode"]):
        raise ValueError("The DPA replay belongs to a different GUI capture")
    projection = audit["active"]["projection"]
    replay = projection["replay"]
    if not replay["all_incident"]:
        return None
    if (replay["replayed"] != summary["specimen"] or projection["specimen"] != summary["specimen"]
            or projection["camera"] != len(camera_ids) or not 0. <= replay["max_endpoint_difference_mm"] <= 1.e-6):
        raise ValueError("Incomplete projection replay or mismatched endpoints")
    rows = [r for r in replay["camera_survivor_margins"] if r["key"] == DPA]
    if len(rows) != 1:
        raise ValueError("Missing or duplicate DPA aperture")
    row = rows[0]
    if (row["kind"] != "aperture" or row["radius_mm"] != aperture.radius_mm
            or not abs(row["z_mm"]-aperture.z_mm) <= .5*thickness_mm+1.e-9 or row["id"] not in camera_ids
            or not 0. <= row["sampled_clearance_mm"] <= row["radius_mm"]):
        raise ValueError("Invalid DPA clearance or source identity")
    return dict(sampled_axis_diameter_mm=2.*(row["radius_mm"]-row["sampled_clearance_mm"]),
                clearance_mm=row["sampled_clearance_mm"], z_mm=row["z_mm"], source_id=row["id"])


def capture(run):
    mesh = verified_mesh(run)
    request = json.loads((run/"job.json").read_bytes())
    context = request["context"]
    summary = json.loads((run/"measurement.json").read_bytes())
    result = json.loads((run/"data/result.json").read_bytes())
    if (any(summary[k] != result[k] for k in result)
            or any(context[k] != summary[k] for k in ("mode", "illumination", "method"))
            or request["count"] != summary["count"] or summary["method"] != "coil"
            or summary["step_mm"] != request["step_mm"] or request["step_mm"] != .05
            or summary["stationary"] is not True):
        raise ValueError("Use matching stationary high-accuracy Ideal Coil captures at 0.05 mm")
    state = restore_job(request)
    camera = state.camera
    if (state.ac_deflector.scan_enabled or state.descan_deflector.scan_enabled
            or [r.key for r in state.recording_planes if r.inserted] != [camera.key]
            or summary["landmarks"] != _landmarks(state) or specimen_metrics(run/"data", result) is None):
        raise ValueError("Expected a stationary column with the camera as sole receiver")
    apertures = {a.key: [a.z_mm, a.radius_mm, a.offset_x_mm, a.offset_y_mm] for a in state.apertures
                 if a.enabled and getattr(a, "installed", True)}
    if DPA not in apertures or any(row.get("windings") or row.get("pack_currents_a")
                                  for row in state.ideal_coil_inputs.values()):
        raise ValueError("Require the original winding packs and installed DPA")
    setup = dict(mesh=mesh, implementation=context["state"]["implementation"], count=request["count"],
                 inputs=sorted(item["sha256"] for item in context["state"]["external_inputs"]),
                 voltage_kv=state.beam_voltage_kv, landmarks=summary["landmarks"], apertures=apertures,
                 camera=[camera.geometry, camera.outer_width_mm, camera.inner_diameter_mm, camera.pixels],
                 emitted_ua=state.electron_gun.emitted_current_a*1.e6)
    with input_io.input_scope(state, inherit=False):
        source = state.electron_gun.emit(request["count"])
    with np.load(run/"data/electrons.npz", allow_pickle=False) as rows:
        if (not np.array_equal(rows["source_id"], source.ray_id)
                or not np.array_equal(rows["weight"], source.weight)):
            raise ValueError("Source identities or weights changed")
        report = camera_result(rows, summary, camera, setup["emitted_ua"])
        ids = rows["source_id"][rows["component"] == camera.key]
    report.update(request_sha256=summary["request_sha256"], electrons_sha256=summary["electrons_sha256"],
                  dpa=None)
    if (run/"gradient.json").exists():
        audit = json.loads((run/"gradient.json").read_bytes())
        aperture = next(a for a in state.apertures if a.key == DPA)
        dpa = next(part for part in state._resolved_assembly.parts if part.key == DPA)
        report["dpa"] = dpa_envelope(audit, summary, aperture, dpa.data["plate_thickness_mm"], ids)
        windings = audit["active"]["windings"]
        setup["windings"] = {key: [windings[key]["geometry_sha256"], windings[key]["turns"]]
                             for key in KEYS}
    name = summary["illumination"].removesuffix("_probe")+"-"+summary["mode"]
    return name, setup, report


def compare(baseline, current):
    reference = None
    runs = {name: {} for name in CASES}
    for stage, paths in (("baseline", baseline), ("current", current)):
        if len(paths) == 1:
            paths = [paths[0]/sub for sub in ("rni", "rnd", "rmi", "rmd")]
        for run in paths:
            name, setup, data = capture(run)
            if name not in runs or stage in runs[name]:
                raise ValueError("Unexpected or duplicate illumination and projection combination")
            if reference is None:
                reference = setup
            if setup != reference:
                raise ValueError("Mesh, instrument, sampling or availability of winding audits differs")
            runs[name][stage] = data
    for row in runs.values():
        if len(row) != 2:
            raise ValueError("Supply all four GUI runs for each calibration")
        a, b = row["baseline"], row["current"]
        row["change_mm"] = {k: b[k]-a[k] for k in DIAMETERS}
        row["change_camera_ua"] = b["camera_ua"]-a["camera_ua"]
        if a["dpa"] and b["dpa"]:
            row["change_dpa_axis_diameter_mm"] = (b["dpa"]["sampled_axis_diameter_mm"]
                                                  - a["dpa"]["sampled_axis_diameter_mm"])
    return dict(setup=reference, runs=runs,
                camera_metric="Twice the current-weighted radial quantile about the received-current centroid",
                dpa_metric="Twice the maximum sampled radius about the DPA axis for camera survivors in a full replay")


def plot(path, comparison):
    """Each panel has its own physical scale, shared between calibrations."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    ink, grey = "#172f49", "#52677b"
    colors = ["#b35616", "#007a79"]
    fig = Figure(figsize=(13.5, 8.), dpi=150, facecolor="white")
    axes = fig.subplots(2, 2)
    fig.subplots_adjust(left=.084, right=.975, top=.80, bottom=.165, wspace=.25, hspace=.71)
    fig.text(.037, .921, "Camera beam diameters", color=ink, weight="bold", fontsize=20)
    fig.text(.038, .875, "Diameter enclosing each fraction of received current, measured about the beam centroid.",
             color=grey, fontsize=11.5)
    fig.legend(handles=[Patch(color=color, label=title) for color, title in zip(colors, ("Previous", "Current"))],
               loc="upper right", bbox_to_anchor=(.98, .96), frameon=False, ncol=2, fontsize=11.)
    for ax, (name, row) in zip(axes.flat, comparison["runs"].items(), strict=True):
        probe, mode = name.split("-")
        values = np.array([[row[stage][d] for d in DIAMETERS] for stage in ("baseline", "current")])
        unit, scale = ("nm", 1.e6) if values.max() < .001 else ("mm", 1.)
        values *= scale
        title = f"{probe.capitalize()}probe {mode}"
        caption = f"Camera current   {row['baseline']['camera_ua']:.5f} → {row['current']['camera_ua']:.5f} µA"
        ax.set_title(title, loc="left", weight="bold", color=ink, pad=10)
        ax.set_title(caption, loc="right", fontsize=9.5, color=grey, pad=10)
        for offset, color, diam in zip((-.19, .19), colors, values, strict=True):
            bars = ax.bar(np.arange(4)+offset, diam, width=.355, color=color)
            ax.bar_label(bars, labels=[f"{v:.4g}" for v in diam], fontsize=9., color=ink, padding=3)
        ax.set_xticks(range(4), ["D50", "D95", "D99.9", "D100"])
        ax.set_ylim(0., max(1.e-9, 1.2*values.max()))
        ax.set_ylabel(f"Diameter ({unit})", color=ink)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dbe4ed", lw=.75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#99adbc")
        ax.tick_params(colors=ink)
        if row["baseline"]["dpa"] and row["current"]["dpa"]:
            old, new = (row[stage]["dpa"]["sampled_axis_diameter_mm"] for stage in ("baseline", "current"))
            ax.text(0., -.235, f"DPA peak diameter about the aperture axis   {old:.5f} → {new:.5f} mm",
                    color=grey, fontsize=9.5, transform=ax.transAxes)
    fig.text(.038, .032, "D100 encloses every positive-current arrival. Each panel has its own scale.",
             color=grey, fontsize=10.5)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--baseline", type=Path, nargs="+", required=True)
    parser.add_argument("--current", type=Path, nargs="+", required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    comparison = compare(args.baseline, args.current)
    args.output.write_text(json.dumps(comparison, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if args.plot:
        plot(args.plot, comparison)
    for case, row in comparison["runs"].items():
        print(case, "D95 (mm)", row["baseline"]["d95_mm"], row["current"]["d95_mm"])


if __name__ == "__main__":
    main()
