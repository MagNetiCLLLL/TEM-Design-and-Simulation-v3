"""Recount the detector packets, calibration shifts and selection controls after checkout."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from temsim.fem import eels_mesh, eels_native, eels_stable
from temsim.fem.eels_volume import DRIVES
from tools.nanoprobe_total_field import eels_audit, eels_stability


def paired(root):
    """Rebuild the full tables, including independent histograms of the endpoint arrays."""
    runs = root / "runs"
    with TemporaryDirectory() as t:
        audit = eels_audit.audit(
            runs / "survey",
            runs / "band",
            Path(t) / "check",
            [runs / key for key in ("high", "reference", "old", "original")],
        )
        control = eels_audit.audit(runs / "original", runs / "old", Path(t) / "check-old")
        for table in ("check", "check-old"):
            for file in ("spectrum.csv", "verification.json"):
                rel = Path(table) / file
                if (Path(t) / rel).read_text(encoding="utf8") != (root / rel).read_text(encoding="utf8"):
                    raise ValueError(f"Mismatch in {rel}")
    records = {}
    for name in ("survey", "band", "reference", "high", "old", "original"):
        # load_result was already run by the independent endpoint audit.
        r = json.loads((runs / name / "result.json").read_text(encoding="utf8"))
        if not eels_mesh.is_fixed(r["field"]) or not eels_mesh.fixed_column(r["column"]):
            raise ValueError("Mesh lock missing")
        if r["sensor"]["uncalibrated_hits"]:
            raise ValueError("Uncalibrated impacts")
        if name in ("survey", "band", "high"):
            drives = eels_stable.installed(r["field"], r["column"]["reference_ev"], r["target_um_ev"])
            if not r["stable_focus"] or not np.array_equal(drives, [r["drives_a"][k] for k in DRIVES]):
                raise ValueError("Installed and measured currents disagree")
        records[name] = r
    eels_native.require_survey(records["reference"], 12000)
    if (
        records["high"]["target_um_ev"] != eels_stable.HIGH_GAIN
        or records["high"]["guard_gap_mm"] != eels_stable.GUARD_UM / 1000
        or records["high"]["strip_centre_loss_ev"] != eels_stable.CENTRE_LOSS_EV
        or tuple(records["band"]["blade_trim_um"]) != eels_stable.BAND_TRIM_UM
        or records["old"]["blade_trim_um"] != [-0.06, -0.03]
        or any((x["centre_ev"], x["width_ev"]) != (16.7, 3.2) for x in (audit, control))
    ):
        raise ValueError("Operating point changed")
    col = records["survey"]["column"]
    print(root.name, col["emitted"], "launches, audited all six exposures")
    print("Outer spans", *(records[k]["measurement"]["half_span_ev"] for k in ("reference", "high")))
    for key in ("selection", "specimen_band"):
        for weight in (False, True):
            values = [r[key]["weighted"] if weight else r[key] for r in (control, audit)]
            print(
                key,
                "current" if weight else "count",
                *(f"purity {x['purity']:.6%} transmission {x['transmission']:.6%}" for x in values),
            )
    return records["survey"]


def verify(root):
    train = paired(root / "training")
    validation = paired(root)
    a, b = (r["column"] for r in (train, validation))
    if (a["emitted"], b["emitted"]) != (131072, 1048576) or (
        a["specimen"]["seed"] == b["specimen"]["seed"]
        or {s["seed"] for s in a["source_sampling"]["runs"]}
        & {s["seed"] for s in b["source_sampling"]["runs"]}
        or a["illumination_sha256"] != b["illumination_sha256"]
        or a["source_sha256"] != b["source_sha256"]
        or a["projector"]["field_sha256"] != b["projector"]["field_sha256"]
        or a["projector"]["currents_a"] != b["projector"]["currents_a"]
        or train["field"]["digest"] != validation["field"]["digest"]
        or train["drives_a"] != validation["drives_a"]
    ):
        raise ValueError("Expected disjoint randomizations and identical installed optics")
    for folder, shift in (("specimen", "Si exit before projection"), ("entry", "spectrometer entrance")):
        records = eels_stability.verify(root / folder, [root / "runs" / k for k in ("reference", "high")])
        if records["energy_shift_at"] != shift:
            raise ValueError("Different calibration geometry")
        for name, item in records["settings"].items():
            print(
                shift,
                name,
                "stable",
                item["stable"],
                "median ratios",
                *[x["doublet"]["median_ratio"] for x in item["cases"]],
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", nargs="?", type=Path, default=Path(__file__).parent)
    verify(p.parse_args().root)
