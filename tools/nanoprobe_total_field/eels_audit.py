"""Cross-check a slit test against an open exposure and export every detector channel."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import json

import numpy as np

from temsim.fem.eels_joint import load_result


def recount(r, a):
    # Deliberately independent of the channel assignment implementation.
    edges = (np.arange(r["pixels"] + 1) - r["pixels"] / 2) * r["pitch_um"] * 0.001
    x, y = a["detector_x_mm"], a["detector_y_mm"]
    inside = (abs(y) <= r["active_height_mm"] / 2) & (x < edges[-1])
    counts, _ = np.histogram(x[inside], edges)
    if not np.array_equal(counts, a["counts"]):
        raise ValueError("Independent finite-strip histogram failed")
    return dict(
        launched=r["column"]["emitted"],
        detected=int(counts.sum()),
        total_pA=float(a["weighted_counts"].sum() * 1.0e6),
        zero_loss=r["measurement"]["zero_hits"],
        inelastic=r["measurement"]["inelastic_hits"],
        fwhm_ev=r["sensor"]["fwhm_ev"],
        uncalibrated=r["sensor"]["uncalibrated_hits"],
        events=r["events"],
    )


def audit(open_folder, selected_folder, output, controls=()):
    r, a = load_result(open_folder)
    s, b = load_result(selected_folder)
    if r["slit_ev"] is not None or s["slit_ev"] is None:
        raise ValueError("Supply an open and a selected measurement in that order")
    if (
        r["field"]["digest"] != s["field"]["digest"]
        or any(
            not np.array_equal(a[k], b[k])
            for k in ("source_ids", "current_uA", "energy_ev", "entrance", "incident_ev", "loss_ev")
        )
        or not np.allclose(
            list(r["drives_a"].values()), list(s["drives_a"].values()), rtol=1.0e-8, atol=1.0e-8
        )
    ):
        raise ValueError("The two measurements do not share source IDs, projector and filter drives")
    hits = b["pixel"] >= 0
    if not np.array_equal(a["pixel"][hits], b["pixel"][hits]):
        raise ValueError("Closing the blades changed a surviving pixel ID")
    if not np.all(abs(b["slit_x_mm"][hits] - s["slit_centre_mm"]) <= s["slit_gap_um"] * 0.0005):
        raise ValueError("Selected hits outside the physical blade opening")
    result = dict(
        open=recount(r, a),
        selected=recount(s, b),
        surviving_pixels_unchanged=True,
        selection=s["sensor"]["selection"],
        specimen_band=s["measurement"]["specimen_band"],
        loss_definition=s["selector_reference"],
        centre_ev=s["centre_ev"],
        width_ev=s["slit_ev"],
    )
    # Recompute each comparison from all finite-strip endpoints. The two
    # blade settings above must have the same currents. These further
    # exposures change drives on the same mesh with identical entrance IDs.
    for folder in controls:
        test, rays = load_result(folder)
        if (
            test["column"] != r["column"]
            or test["field"]["digest"] != r["field"]["digest"]
            or any(
                not np.array_equal(a[k], rays[k])
                for k in ("source_ids", "current_uA", "entrance", "energy_ev", "loss_ev")
            )
            or any(test["sensor"][k] != r["sensor"][k] for k in ("seed", "psf_fwhm_px", "read_noise_e"))
        ):
            raise ValueError("Comparison changed upstream trajectories, FEM field or detector settings")
        record = recount(test, rays)
        record.update(
            dispersion_um_ev=test["dispersion_um_ev"],
            raw_fwhm_ev=test["sensor"]["raw_fwhm_ev"],
            median_error_ev=test["measurement"].get("median_abs_energy_error_ev"),
            selection=test["sensor"]["selection"],
            specimen_band=test["measurement"].get("specimen_band"),
        )
        name = Path(folder).name
        comparisons = result.setdefault("controls", {})
        if name in comparisons:
            raise ValueError("Give comparison folders distinct names")
        comparisons[name] = record
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    with (output / "spectrum.csv").open("w", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "channel",
                "calibrated",
                "loss_eV",
                "open_hits",
                "open_psf_e",
                "open_readout_e",
                "open_pA",
                "selected_hits",
                "selected_psf_e",
                "selected_readout_e",
                "selected_pA",
            ]
        )
        writer.writerows(
            zip(
                range(r["pixels"]),
                a["calibrated"],
                a["loss_axis_ev"],
                *(
                    v
                    for p in (a, b)
                    for v in (p["counts"], p["psf_e"], p["readout_e"], p["weighted_counts"] * 1.0e6)
                ),
            )
        )
    (output / "verification.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("open_folder", "selected_folder", "output"):
        parser.add_argument(key, type=Path)
    parser.add_argument(
        "--controls",
        nargs="+",
        type=Path,
        default=(),
        help="Additional settings to recount using the same source IDs, field and detector",
    )
    result = audit(**vars(parser.parse_args()))
    print("Open and selected sensor recounts passed", result["selected"]["detected"])


if __name__ == "__main__":
    main()
