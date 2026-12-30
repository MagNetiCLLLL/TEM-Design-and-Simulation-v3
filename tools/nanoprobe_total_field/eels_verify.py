"""Recount the four independent EELS acceptance runs and export their channel counts."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from temsim.fem.eels import load_result


def verify(open_beam, selected, unresolved, replay, output):
    """Check identical sampling, a blinded replay, finite blades and a negative control."""
    records = [load_result(d) for d in (open_beam, selected, unresolved, replay)]
    expected = ("PASS", "SELECTED", "FAIL", "MEASURED")
    (r, a), (s, b), (t, c), (u, d) = records
    if tuple(row["status"] for row, _ in records) != expected:
        raise ValueError("Unexpected separation, selection, negative control or replay verdict")
    for row, packet in records:
        if (
            any(row[k] != r[k] for k in ("voltage_kv", "refine", "emitted", "pixels", "pitch_um"))
            or not np.array_equal(a["entrance"], packet["entrance"])
            or not np.allclose(a["loss_axis_ev"], packet["loss_axis_ev"], atol=1.0e-5, rtol=0.0)
        ):
            raise ValueError("Source, mesh or calibration mismatch")
        # Rebuild the spectrum from sensor coordinates without using channel IDs.
        edges = (np.arange(r["pixels"] + 1) - r["pixels"] / 2) * r["pitch_um"] * 0.001
        x, y = packet["detector_x_mm"], packet["detector_y_mm"]
        inside = (abs(y) <= r["active_height_mm"] / 2) & (x < edges[-1])
        counts, _ = np.histogram(x[inside], bins=edges)
        if not np.array_equal(counts, packet["counts"]):
            raise ValueError("Geometric sensor recount failed")
    if (
        not all(np.array_equal(a["energy_ev"], p["energy_ev"]) for p in (b, d))
        or not np.array_equal(a["pixel"], d["pixel"])
        or u["lines"]
        or u["slit_ev"] is not None
    ):
        raise ValueError("The unlabelled replay or blade experiment did not use the same electrons")
    if (
        len(t["peaks"]) != 1
        or t["spacing_ev"] >= r["spacing_ev"]
        or t["detected"] != r["emitted"]
        or not np.array_equal(a["source_line"], c["source_line"])
        or not np.allclose(
            a["energy_ev"] - c["energy_ev"],
            (t["spacing_ev"] - r["spacing_ev"]) * a["source_line"],
            rtol=0.0,
            atol=1.0e-7,
        )
    ):
        raise ValueError("Negative control must merge the lines without losing electrons")
    keep = b["pixel"] >= 0
    front = abs(a["slit_x_mm"] - s["slit_centre_mm"]) <= s["slit_gap_um"] * 0.0005
    if (
        not np.array_equal(a["source_line"], b["source_line"])
        or not np.array_equal(a["pixel"][keep], b["pixel"][keep])
        or np.any(~front & keep)
        or s["events"]["slit"] + keep.sum() != r["emitted"]
    ):
        raise ValueError("A blade survivor changed identity, channel or slit acceptance")
    target = np.flatnonzero(abs(r["spacing_ev"] * np.arange(3) - s["centre_ev"]) <= s["slit_ev"] / 2).item()
    group = a["source_line"] == target
    counts = np.bincount(a["source_line"][keep], minlength=3)
    result = dict(
        open_peaks=r["peaks"],
        valley_ratios=r["valley_ratios"],
        labelled_check=r["lines"],
        merged_peaks=t["peaks"],
        replay_identical=True,
        selected_counts=counts.tolist(),
        target_transmission=counts[target] / group.sum(),
        selected_purity=counts[target] / keep.sum(),
        slit_stops=s["events"]["slit"],
        additional_stops_inside_blades=int(np.sum(front & ~keep)),
        gap_um=s["slit_gap_um"],
        archives=[record["sha256"] for record, _ in records],
    )
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "spectrum.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(["channel", "loss_eV", "calibrated", "open", "selected", "unresolved", "replay"])
        writer.writerows(
            zip(range(r["pixels"]), a["loss_axis_ev"], a["calibrated"], *(p["counts"] for _, p in records))
        )
    (output / "verification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("open_beam", "selected", "unresolved", "replay", "output"):
        parser.add_argument(key, type=Path)
    result = verify(**vars(parser.parse_args()))
    print(f"Detector recount and replay verified. Selected purity {result['selected_purity']:.4%}")


if __name__ == "__main__":
    main()
