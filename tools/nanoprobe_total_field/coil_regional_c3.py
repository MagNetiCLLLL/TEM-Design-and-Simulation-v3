r"""Locate signed contributions to the magnetic C3 integral of Ideal Coil imaging.

python -m tools.nanoprobe_total_field.coil_regional_c3 regions.json \
    --baseline-request previous/job.json --request current/job.json --plot regions.png

The center-to-center interval omits the entrance half of IL. Winding edges and
midpoints between neighboring centers give two wider windows. The 1900 mm
cut retains the earlier relay comparison. All cuts sample one continuous
integral per job, including fringe fields from every round winding.

Add --entrance to partition the projection at the rear objective pack,
DL and the IL entrance. Each window then starts at the specimen. The
plot compares the cumulative integrals and their signed difference.

The JSON gives planes_mm and cumulative_mm for baseline and active jobs.
Rows in segments tile the full path. Rows in windows overlap. Each row
records both z_mm endpoints, baseline_mm, active_mm, signed change_mm
(active minus baseline) and reduction_in_magnitude_percent (null for a
zero baseline).
"""
import argparse
import hashlib
from itertools import pairwise
import json
from pathlib import Path

import numpy as np

from temsim.coil_projector import OBJECTIVE, PROJECTORS
from temsim.editor_batch_gun import restore_job
from temsim.magnetic_geometry import objective_layer_intervals_mm
from tools.nanoprobe_total_field.coil_spherical_field import profile


SEGMENTS = {
    "specimen_to_1900": ("specimen", "1900"),
    "1900_to_midpoint": ("1900", "DL_IL_midpoint"),
    "upstream_of_IL": ("DL_IL_midpoint", "IL"),
    "IL_to_P1": ("IL", "P1"),
    "downstream_of_P1": ("P1", "P1_P2_midpoint"),
    "midpoint_to_camera": ("P1_P2_midpoint", "camera"),
}
WINDOWS = {
    "winding_edges": ("IL_start", "P1_end"),
    "midpoints": ("DL_IL_midpoint", "P1_P2_midpoint"),
    "1900_to_camera": ("1900", "camera"),
    "specimen_to_camera": ("specimen", "camera"),
}
ENTRANCE_STATIONS = ("specimen", "OL_start", "OL_end", "DL_start", "DL", "DL_end", "IL_start", "IL", "camera")
ENTRANCE_SEGMENTS = {f"{a}_to_{b}": (a, b) for a, b in pairwise(ENTRANCE_STATIONS)}
ENTRANCE_WINDOWS = {f"specimen_to_{stop}": ("specimen", stop) for stop in
                    ("OL_end", "DL_start", "DL", "1900", "DL_end", "IL_start", "IL", "camera")}


def planes(state, *, entrance=False):
    """Use absolute winding coordinates from the captured physical assembly."""
    cuts = {"specimen": state.sample.z_mm, "1900": 1900., "camera": state.camera.z_mm}
    for label, key in zip(("DL", "IL", "P1", "P2"), PROJECTORS, strict=True):
        part, = (p for p in state._resolved_assembly.parts
                 if p.data.get("mechanical_profile") == "magnetic_excitation_coil"
                 and p.data.get("field_source_key") == key)
        cuts[label] = part.center_z_mm
        if entrance and label in ("DL", "IL") and part.data.get("material_intervals_mm"):
            raise ValueError("The entrance audit requires a single full DL and IL winding")
        if label in ("IL", "P1") or (entrance and label == "DL"):
            cuts[label+"_start"], cuts[label+"_end"] = part.start_z_mm, part.end_z_mm
    cuts["DL_IL_midpoint"] = (cuts["DL"]+cuts["IL"])*.5
    cuts["P1_P2_midpoint"] = (cuts["P1"]+cuts["P2"])*.5
    order = ("specimen", "DL", "IL_start", "IL")
    if entrance:
        if any(state.ideal_coil_inputs.get(key, {}).get("windings") for key in (OBJECTIVE, *PROJECTORS[:2])):
            raise ValueError("The entrance audit requires installed OL, DL and IL windings")
        # The OL child envelope straddles the specimen. The field provider
        # resolves the two occupied packs from the parent yoke and coil inset.
        lens = state._resolved_assembly.part(OBJECTIVE)
        front, rear = objective_layer_intervals_mm(lens.data, lens.start_z_mm, "magnetic_excitation_coil")
        if not front[1] < cuts["specimen"] < rear[0]:
            raise ValueError("Expected objective packs on either side of the specimen")
        cuts["OL_start"], cuts["OL_end"] = rear
        cuts["OL"] = sum(rear)*.5
        order = ENTRANCE_STATIONS[:-1]
    order += ("IL_end", "P1_start", "P1", "P1_end", "P2", "camera")
    if (not np.isfinite(list(cuts.values())).all() or np.any(np.diff([cuts[k] for k in order]) <= 0.)
            or not cuts["specimen"] < cuts["1900"] < cuts["DL_IL_midpoint"]):
        raise ValueError("Invalid projector positions or reporting cuts")
    return dict(sorted(cuts.items(), key=lambda item: item[1]))


def capture(path, *, entrance=False):
    """Reuse the signed total field, unit-slope ray and camera checks."""
    raw = path.read_bytes()
    info, (_, _, _, z, _, cumulative) = profile(path)
    if hashlib.sha256(raw).hexdigest() != info["request_sha256"]:
        raise ValueError("Imaging request changed during field evaluation")
    info["planes_mm"] = planes(restore_job(json.loads(raw)), entrance=entrance)
    return info, z, cumulative


def summarize(info, z, cumulative):
    """Interpolate cumulative values at cuts, without resetting the ray."""
    cuts = info["planes_mm"]
    if (z.ndim != 1 or cumulative.shape != z.shape or len(z) < 2 or np.any(np.diff(z) <= 0.)
            or not np.isfinite([z, cumulative]).all() or cumulative[0] != 0.
            or not np.allclose(z[[0, -1]], [cuts["specimen"], cuts["camera"]], rtol=0., atol=1.e-8)):
        raise ValueError("Expected a finite cumulative integral from specimen to camera")
    values = {k: float(np.interp(at, z, cumulative)) for k, at in cuts.items()}
    return dict(request_sha256=info["request_sha256"], camera_angular_response_mm=info["camera_angular_response_mm"],
                integral_c3_mm=values["camera"], cumulative_mm=values)


def compare(baseline, active):
    old, new = baseline[0], active[0]
    for key in ("illumination", "planes_mm"):
        if old[key] != new[key]:
            raise ValueError(f"Changed {key} between imaging jobs")
    if old["windings"].keys() != new["windings"].keys():
        raise ValueError("Changed winding set")
    for key, winding in old["windings"].items():
        for prop in ("geometry_sha256", "turns"):
            if winding[prop] != new["windings"][key][prop]:
                raise ValueError(f"{key} changed {prop}")
    previous, current = summarize(*baseline), summarize(*active)
    cuts = old["planes_mm"]
    segments, windows = (ENTRANCE_SEGMENTS, ENTRANCE_WINDOWS) if "OL_end" in cuts else (SEGMENTS, WINDOWS)

    def interval(start, stop):
        a, b = (case["cumulative_mm"][stop]-case["cumulative_mm"][start] for case in (previous, current))
        return dict(z_mm=[cuts[start], cuts[stop]], baseline_mm=a, active_mm=b, change_mm=b-a,
                    reduction_in_magnitude_percent=100.*(1.-abs(b/a)) if a else None)

    return dict(illumination=old["illumination"], planes_mm=cuts, baseline=previous, active=current,
                segments={key: interval(*pair) for key, pair in segments.items()},
                windows={key: interval(*pair) for key, pair in windows.items()},
                definition="Signed differences of the cumulative magnetic C3 integral at 300 kV and 0.05 mm "
                           "sampling. Segments partition the path. Windows overlap. Change is active minus "
                           "baseline. Each interval includes all round fields. Only the full integral at "
                           "a conjugate represents an object-referred coefficient.")


def plot(path, report, baseline, active):
    from matplotlib.figure import Figure

    fig = Figure(figsize=(12.6, 7.9), dpi=160)
    ink, muted = "#172f49", "#49637b"
    colors = ("#b35616", "#007a79")
    cuts = report["planes_mm"]
    probe = report["illumination"].replace("_", "").capitalize()
    entrance = "OL_end" in cuts
    if entrance:
        heading = "Spherical aberration from the specimen to IL"
        note = "Shading marks the rear OL pack, DL and IL. Dashed lines mark their centers."
        windings = ("OL", "DL", "IL")
        panels = (("Cumulative magnetic C3", "specimen", "IL", 1., "mm"),
                  ("Change from the previous setting", "specimen", "IL", 1000., "µm"))
        highlight = "specimen_to_IL_start"
        labels = (("specimen_to_OL_end", "Specimen to rear OL exit"),
                  ("specimen_to_DL_start", "Specimen to DL entrance"),
                  ("specimen_to_DL", "Specimen to DL center"),
                  ("specimen_to_DL_end", "Specimen to DL exit"),
                  ("specimen_to_IL_start", "Specimen to IL entrance"),
                  ("specimen_to_camera", "Specimen to camera"))
    else:
        heading = "Spherical aberration along the imaging relay"
        note = "Shading marks the IL and P1 windings. Each curve starts at the left edge of its panel."
        windings = ("IL", "P1")
        panels = (("From the 1,900 mm reference plane", "1900", "P1_P2_midpoint", 1., "mm"),
                  ("From IL center to P1 center", "IL", "P1", 1000., "µm"))
        highlight = "IL_to_P1"
        labels = (("upstream_of_IL", "DL / IL midpoint to IL center"),
                  ("IL_to_P1", "IL center to P1 center"),
                  ("winding_edges", "IL entrance to P1 exit"),
                  ("midpoints", "DL / IL to P1 / P2 midpoints"),
                  ("1900_to_camera", "Reference plane to camera"),
                  ("specimen_to_camera", "Specimen to camera"))
    fig.text(.055, .93, heading, color=ink, weight="bold", fontsize=19)
    fig.text(.055, .882, f"{probe}    /    300 kV     •     {note}", color=muted, fontsize=10.8)
    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=.082, right=.957, top=.77, bottom=.45, wspace=.26)
    for ax, (title, start, stop, scale, unit) in zip(axes, panels, strict=True):
        lo, hi = cuts[start], cuts[stop]
        ax.set_title(title, color=ink, fontsize=12, weight="bold", loc="left", pad=10)
        for key in windings:
            ax.axvspan(cuts[key+"_start"], cuts[key+"_end"], color="#edf2f7", zorder=0)
            ax.axvline(cuts[key], color=muted, lw=.8, ls="--")
            align = "left" if cuts[key] == lo else "right" if cuts[key] == hi else "center"
            ax.text(cuts[key], .95, key, transform=ax.get_xaxis_transform(), color=muted,
                    weight="bold", ha=align, va="top", bbox=dict(facecolor="white", edgecolor="none", pad=2.))
        if entrance and ax is axes[1]:
            # Difference at common axial positions. Preserve the sign, including
            # local reversals within each winding.
            grid = np.union1d(baseline[1], active[1])
            grid = np.r_[lo, grid[(grid > lo) & (grid < hi)], hi]
            delta = np.interp(grid, *active[1:])-np.interp(grid, *baseline[1:])
            ax.axhline(0., color=muted, lw=.9)
            ax.plot(grid, scale*delta, color=ink, lw=1.8)
            edges = [cuts[key] for key in ("OL_end", "DL_start", "DL", "DL_end", "IL_start")]
            ax.scatter(edges, scale*np.interp(edges, grid, delta), s=25., facecolors="white",
                       edgecolors=ink, zorder=3)
            ax.set_ylabel(f"Current − previous ({unit})", color=ink)
        else:
            for row, case, color, label, style in zip((baseline, active), ("baseline", "active"), colors,
                                                     ("Previous", "Current"), ("--", "-"), strict=True):
                _, z, cumulative = row
                grid = np.r_[lo, z[(z > lo) & (z < hi)], hi]
                values = np.interp(grid, z, cumulative)-report[case]["cumulative_mm"][start]
                # Overlay thin dashes when the specimen integrals nearly coincide.
                overlap = entrance and case == "baseline"
                ax.plot(grid, scale*values, color=color, lw=1.3 if overlap else 2., ls=style,
                        label=label, zorder=3 if overlap else 2)
            ax.set_ylabel(f"Signed cumulative C3 ({unit})", color=ink)
        ax.set_xlim(lo, hi)
        ax.margins(y=.19)
        ax.set_xlabel("Distance from emitting tip (mm)", color=ink)
        ax.spines[["top", "right"]].set_visible(False)
        ax.tick_params(colors=muted)
        ax.grid(axis="y", color="#d7e1ea", lw=.7)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper right", bbox_to_anchor=(.964, .97),
               frameon=False, ncol=2, fontsize=11)
    columns = (("Interval", .055, ink, "left"), ("Axial range (mm)", .465, muted, "right"),
               ("Previous (mm)", .635, colors[0], "right"),
               ("Current (mm)", .795, colors[1], "right"), ("Change (mm)", .95, ink, "right"))
    for name, x, color, align in columns:
        fig.text(x, .315, name, color=color, weight="bold", ha=align)
    rows = {**report["segments"], **report["windows"]}
    for i, (key, title) in enumerate(labels):
        row = rows[key]
        lo, hi = row["z_mm"]
        values = (title, f"{lo:.2f} – {hi:.2f}", f"{row['baseline_mm']:.6f}", f"{row['active_mm']:.6f}",
                  f"{row['change_mm']:+.6f}")
        for value, (_, x, color, align) in zip(values, columns, strict=True):
            fig.text(x, .273-.039*i, value, color=color, ha=align,
                     weight="bold" if key == highlight else "normal")
    fig.text(.055, .022, "Intervals overlap. Change is current minus previous. Each interval includes fields "
             "from all round windings.", color=muted, fontsize=9.5)
    fig.savefig(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("output", type=Path, help="Write signed segment and window comparisons as JSON")
    parser.add_argument("--baseline-request", type=Path, required=True, help="Previous imaging job.json")
    parser.add_argument("--request", type=Path, required=True, help="Current imaging job.json")
    parser.add_argument("--plot", type=Path, help="Optional cumulative C3 comparison PNG")
    parser.add_argument("--entrance", action="store_true",
                        help="Measure from the specimen through the rear OL pack, DL and IL entrance")
    args = parser.parse_args()
    outputs = [args.output] + ([args.plot] if args.plot else [])
    paths = {p.resolve() for p in outputs}
    if len(paths) != len(outputs) or paths & {args.baseline_request.resolve(), args.request.resolve()}:
        parser.error("Use separate report, plot and input paths")
    baseline = capture(args.baseline_request, entrance=args.entrance)
    active = capture(args.request, entrance=args.entrance)
    report = compare(baseline, active)
    if args.plot:
        plot(args.plot, report, baseline, active)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if args.entrance:
        print("Specimen to IL entrance", report["windows"]["specimen_to_IL_start"])
    else:
        print("IL to P1 centers", report["segments"]["IL_to_P1"])


if __name__ == "__main__":
    main()
