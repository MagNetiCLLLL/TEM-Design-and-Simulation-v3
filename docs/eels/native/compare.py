"""Paired diagnostics on actual detector impacts. Does not generate or adjust spectra."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    root = Path(__file__).resolve().parents[3]
    sys.path[:0] = [str(root), str(root / "src")]

from temsim.fem.eels_joint import load_result
from temsim.fem.eels_native import require_survey


def _paired(folder, names):
    first, second = [load_result(folder / name) for name in names]
    (r, a), (s, b) = first, second
    if (
        r["column"] != s["column"]
        or r["field"]["digest"] != s["field"]["digest"]
        or any(r["sensor"][key] != s["sensor"][key] for key in ("seed", "read_noise_e", "psf_fwhm_px"))
        or any(
            not np.array_equal(a[key], b[key])
            for key in ("source_ids", "energy_ev", "entrance", "current_uA", "loss_ev", "incident_ev")
        )
    ):
        raise ValueError("The two exposures are not matched")
    return first, second


def focus(folder):
    old, new = _paired(folder, ("narrow", "high"))
    require_survey(old[0], 4800)
    require_survey(new[0], 12000)
    a, b = old[1], new[1]
    common = (a["pixel"] >= 0) & (b["pixel"] >= 0)
    zero = a["loss_ev"] == 0
    same = common & zero
    out = {
        "common_hits": int(common.sum()),
        "common_zero": int(same.sum()),
        "zero_at_entrance": int(zero.sum()),
        "distinct_zero_entrance_energies_rounded_to_1uev": len(np.unique(a["energy_ev"][zero].round(6))),
    }
    for name, (r, data) in zip(("narrow", "high"), (old, new)):
        # The full readout width includes all losses and the detector.
        # Only the paired transfer error below uses kinetic-energy truth.
        if r["sensor"]["uncalibrated_hits"] or r["slit_ev"] is not None:
            raise ValueError("Need two fully calibrated, unselected zero-loss exposures")
        axis = data["loss_axis_ev"]
        pixels = data["pixel"][same]
        kinetic = r["column"]["reference_ev"] - data["energy_ev"][same]
        error = np.abs(axis[pixels] - kinetic)
        sensor = r["sensor"]
        # At high dispersion, discrete parent energies can leave several
        # separate islands above half height. Report the outer span as well
        # as the local interpolated FWHM returned by the detector.
        raw = data["readout_e"]
        top = np.flatnonzero(raw >= raw.max() / 2)
        out[name] = {
            "hits": r["detected"],
            "zero_hits": r["measurement"]["zero_hits"],
            "zero_transmission": r["measurement"]["zero_hits"] / int(zero.sum()),
            "detected_pA": r["measurement"]["detected_pA"],
            "strip_edge_channels_ev": axis[[0, -1]].tolist(),
            "local_mev_per_channel": r["ev_per_pixel"] * 1000,
            "local_psf_fwhm_mev": r["ev_per_pixel"] * 1000 * sensor["psf_fwhm_px"],
            "native_fwhm_ev": sensor["fwhm_ev"],
            "half_height_islands": int(1 + np.sum(np.diff(top) > 1)),
            "outer_half_height_channel_span_ev": float(axis[top[-1]] - axis[top[0]]),
            "common_zero_interquartile_span_ev": float(np.ptp(np.percentile(axis[pixels], [25, 75]))),
            "native_fwtm_ev": sensor["fwtm_ev"],
            "peak_ev": sensor["peak_ev"],
            "common_zero_pixel_error_mev_p50_p95_p99": np.percentile(error * 1000, [50, 95, 99]).tolist(),
        }
    return out


def blades(folder):
    (r, a), (s, b) = _paired(folder, ("old", "band"))
    before, after = a["pixel"] >= 0, b["pixel"] >= 0
    both = before & after
    if (
        r["drives_a"] != s["drives_a"]
        or r["target_um_ev"] != 480
        or s["target_um_ev"] != 480
        or r.get("blade_trim_um") is not None
        or (r["slit_ev"], r["centre_ev"]) != (3.2, 16.7)
        or (r["slit_ev"], r["centre_ev"]) != (s["slit_ev"], s["centre_ev"])
        or not np.array_equal(a["pixel"][both], b["pixel"][both])
        or not np.array_equal(a["slit_x_mm"], b["slit_x_mm"], equal_nan=True)
    ):
        raise ValueError("Only the blade coordinates should change")
    shifts = np.array(s["blade_trim_um"])
    if not np.allclose(
        (s["slit_centre_mm"] - r["slit_centre_mm"]) * 1000
        + np.array([-0.5, 0.5]) * (s["slit_gap_um"] - r["slit_gap_um"]),
        shifts,
        rtol=0.0,
        atol=1.0e-10,
    ):
        raise ValueError("Inconsistent blade readback")
    gain, lost = after & ~before, before & ~after
    out = {
        "trim_um": shifts.tolist(),
        "before": int(before.sum()),
        "after": int(after.sum()),
        "retained": int(both.sum()),
        "gained": int(gain.sum()),
        "lost": int(lost.sum()),
        "before_pA": r["measurement"]["detected_pA"],
        "after_pA": s["measurement"]["detected_pA"],
    }
    for key, values, left, right in (
        (
            "kinetic",
            r["column"]["reference_ev"] - a["energy_ev"],
            r["sensor"]["selection"],
            s["sensor"]["selection"],
        ),
        ("specimen", a["loss_ev"], r["measurement"]["specimen_band"], s["measurement"]["specimen_band"]),
    ):
        wanted = np.abs(values - r["centre_ev"]) <= r["slit_ev"] * 0.5
        delta = {}
        for col in ("purity", "transmission"):
            delta[col] = 100 * (right[col] - left[col])
            delta["weighted_" + col] = 100 * (right["weighted"][col] - left["weighted"][col])
        out[key] = {
            "target_gained": int((gain & wanted).sum()),
            "target_lost": int((lost & wanted).sum()),
            "before": left,
            "after": right,
            "delta_percentage_points": delta,
        }
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    print(json.dumps({"focus": focus(args.folder), "blades": blades(args.folder)}, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
