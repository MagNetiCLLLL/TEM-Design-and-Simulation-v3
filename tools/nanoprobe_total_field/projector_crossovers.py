"""Compare finite-beam waists and both kinds of paraxial conjugate in three projections."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

from matplotlib.figure import Figure
from matplotlib.lines import Line2D
import numpy as np

from temsim.fem.image_column import REVISION, sections
from temsim.fem.projector_crossovers import validate_survey


CASES = (("imaging", "camera"), ("diffraction", "camera"), ("diffraction", "flu_screen"))
LABELS = ("Imaging camera", "Diffraction camera", "Diffraction screen")
REGIONS = ("post_objective", "corrector_relay", "DL_to_receiver")


def sampling_check(survey):
    """Repeat the vertex estimate on even and odd planes in each accepted basin."""
    z = np.array(survey["z_mm"])
    r2 = np.square(survey["rms_um"])
    shifts = []
    for point in survey["waists"]:
        left, right = point["shoulder_mm"]
        estimates = []
        for offset in (0, 1):
            ids = np.arange(offset, len(z), 2)
            ids = ids[(z[ids] >= left) & (z[ids] <= right)]
            if len(ids) < 3:
                continue
            i = int(np.argmin(r2[ids]))
            if 0 < i < len(ids)-1:
                triplet = ids[i-1:i+2]
                origin = z[ids[i]]
                a, b, _ = np.polyfit(z[triplet]-origin, r2[triplet], 2)
                if a > 0.:
                    estimates.append(float(origin-b/(2*a)-point["z_mm"]))
        shifts.append(estimates)
    return dict(half_sampling_z_shift_mm=shifts,
                count_if_shoulder_ratio_at_least_2=sum(p["shoulder_ratio"] >= 2. for p in survey["waists"]),
                scope="Within each measured basin, repeat the RMS-squared vertex estimate using even and odd "
                      "samples independently. Signed shifts relative to the original estimate. "
                      "This tests observation spacing, with the integration mesh and rays held fixed.")


def inspect(folder, case):
    raw = (folder/"projection.json").read_bytes()
    projection = json.loads(raw)
    cal = projection["calibration"]
    stage = cal["image_corrector"]
    survey = projection["post_crossovers"]
    path = folder/"paths.npz"
    body = sections(shield=True)
    if ((cal["mode"], cal["detector"]) != case or stage.get("revision") != REVISION
            or sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != stage["round_sha256"]
            or projection["validation"]["status"] != "PASS" or survey["status"] != "MEASURED"
            or projection["path_sha256"] != sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f"Invalid projection or trajectory bundle for {case}")
    with np.load(path, allow_pickle=False) as data:
        validate_survey(projection, data["z_mm"], data["all_hit"], data["current_uA"])
        order = np.argsort(data["all_ids"])
        hit_ids = data["all_ids"][order][data["all_hit"][order]]
        if len(hit_ids) != projection["detector_rays"]:
            raise ValueError("Receiver counts disagree")
        detected_sha = sha256(hit_ids.tobytes()).hexdigest()
    first = min(v[0] for v in body["iron"]["TL11shield"]["zr_mm"])
    last = projection["field"]["windows_mm"]["DL"][0]
    bounds = [survey["sample_z_mm"], first, last, survey["detector_z_mm"]]

    def region(at):
        return REGIONS[int(np.searchsorted(bounds[1:-1], at, side="right"))]

    # A source focus within the first observed step and a conjugate inside
    # the final step cannot be bracketed by interior samples on both sides.
    def interior(at):
        return survey["z_mm"][1] <= at <= survey["z_mm"][-2]

    positions = {
        "waist": [row["z_mm"] for row in survey["waists"]],
        "image_B0": [row["z_mm"] for row in cal["intermediate_planes"]["images"]],
        "angular_A0": [row["z_mm"] for row in cal["intermediate_planes"]["diffraction"]],
        "direction_inversion": [z for z in survey["inversion_z_mm"] if interior(z)],
    }
    by_region = {name: {kind: [z for z in values if region(z) == name] for kind, values in positions.items()}
                 for name in REGIONS}
    summary = dict(mode=case[0], receiver=case[1], target=cal["target"],
                   band_optimized=cal.get("band_optimized", False),
                   a_norm=projection["validation"]["a_norm"], b_norm_mm=projection["validation"]["b_norm_mm"],
                   joint_sha256=stage["joint_sha256"], projection_sha256=sha256(raw).hexdigest(),
                   incident_landings_sha256=projection["incident_landings_sha256"],
                   receiver_ids_sha256=detected_sha, interval_edges_mm=bounds,
                   counts={k: len(v) for k, v in positions.items()}, z_mm=positions,
                   endpoint_direction_candidates_mm=[z for z in survey["inversion_z_mm"] if not interior(z)],
                   by_region_mm=by_region, sampling=sampling_check(survey), **{k: survey[k] for k in
                       ("rays", "current_pA", "max_step_mm", "min_shoulder_ratio", "min_half_span_mm",
                        "waists", "other_minima")})
    return summary, survey


def check_comparison(records):
    """Historical and current configurations can share identical specimen states."""
    if len({row["incident_landings_sha256"] for row, _ in records}) != 1:
        raise ValueError("Use three projections from the same measured incident ray set")
    choices = [row["band_optimized"] for row, _ in records]
    if any(type(value) is not bool for value in choices) or len(set(choices)) != 1:
        raise ValueError("Use one Normal B projector calibration for all three receivers")


def plot(records, output):
    fig = Figure(figsize=(12., 9.8), dpi=145)
    ink, gray, blue, gold, purple = "#122c40", "#4a6171", "#087b85", "#bf730c", "#815bad"
    fig.text(.065, .949, "Post-specimen crossovers and conjugate planes", color=ink, fontsize=18, weight="bold")
    fig.text(.065, .911, "Open beam   /   Common receiver hits at all planes in each run   /   "
             "Current-weighted RMS radius about the centroid", color=gray, fontsize=10)
    keys = [Line2D([], [], color=blue, lw=2., marker="o", label="Measured waist"),
            Line2D([], [], color=gold, lw=1.5, label="Specimen image (B = 0)"),
            Line2D([], [], color=purple, lw=1.5, ls="--", label="Angular plane (A = 0)"),
            Line2D([], [], color="#e0ebf4", lw=7, label="Corrector relay")]
    fig.legend(handles=keys, loc="upper left", ncol=4, frameon=False, labelcolor=ink,
               bbox_to_anchor=(.055, .894), fontsize=10)
    end = max(row["interval_edges_mm"][-1] for row, _ in records)
    start = min(row["interval_edges_mm"][0] for row, _ in records)
    for i, ((row, survey), name) in enumerate(zip(records, LABELS, strict=True)):
        ax = fig.add_axes((.084, .615-.245*i, .873, .177))
        z, rms = np.asarray(survey["z_mm"]), np.asarray(survey["rms_um"])
        ax.set_xlim(start-10., end+15.)
        ax.set_yscale("log")
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=gray, labelsize=9, length=0)
        ax.minorticks_off()
        ax.grid(axis="y", color=gray, alpha=.15)
        ax.set_ylabel("RMS (µm)", color=gray, fontsize=10)
        ax.axvspan(*row["interval_edges_mm"][1:3], color="#e0ebf4", alpha=.6, lw=0.)
        for pos in row["z_mm"]["image_B0"]:
            ax.axvline(pos, color=gold, lw=1.3)
        for pos in row["z_mm"]["angular_A0"]:
            ax.axvline(pos, color=purple, lw=1.1, ls="--")
        ax.plot(z, rms, color=blue, lw=1.65)
        for point in row["waists"]:
            ax.plot(point["measured_z_mm"], point["measured_rms_um"], marker="o",
                    color=blue, markeredgecolor="white", ms=7)
        summary = "    ".join(f"{v:.2f}" for v in row["z_mm"]["waist"])
        target = f"{row['target']:,.0f}×" if row["mode"] == "imaging" else f"{row['target']:g} mm"
        ax.set_title(f"{name}   ·   {target}   ·   {row['counts']['waist']} waists    /    {summary}  mm", weight="bold",
                     loc="left", fontsize=11, color=ink, pad=10.)
    fig.text(.50, .074, "Axial position from emitting tip (mm)", ha="center", color=gray, fontsize=10)
    fig.text(.065, .027, "Labels interpolate the minimum of RMS². Dots show the nearest measured planes. "
             "Specimen and receiver endpoints are excluded.", color=gray, fontsize=9)
    fig.savefig(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("imaging", type=Path)
    parser.add_argument("diffraction", type=Path)
    parser.add_argument("screen", type=Path)
    args = parser.parse_args()
    inputs = (args.imaging, args.diffraction, args.screen)
    records = [inspect(folder, case) for folder, case in zip(inputs, CASES, strict=True)]
    check_comparison(records)
    report = dict(schema="normal-b-post-crossovers-v1", method=records[0][1]["scope"],
                  regions=list(REGIONS), scope="z in mm from the emitting tip. Region boundaries are the specimen, "
                  "TL11 shield entrance, DL field entrance and selected receiver. Direction inversions use "
                  "a signed beam moment and can differ from both conjugate planes and 2D crossovers. "
                  "Sign changes within one measured step of either endpoint are recorded separately.",
                  modes=[row for row, _ in records])
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output/"crossovers.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    with (args.output/"crossovers.csv").open("w", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("mode", "receiver", "measurement", "region", "z_from_tip_mm", "z_from_specimen_mm"))
        for row in report["modes"]:
            for region, kinds in row["by_region_mm"].items():
                for kind, points in kinds.items():
                    for point in points:
                        writer.writerow((row["mode"], row["receiver"], kind, region, point,
                                         point-row["interval_edges_mm"][0]))
            print(row["mode"], row["receiver"], row["counts"], row["z_mm"]["waist"])
    plot(records, args.output/"crossovers.png")


if __name__ == "__main__":
    main()
