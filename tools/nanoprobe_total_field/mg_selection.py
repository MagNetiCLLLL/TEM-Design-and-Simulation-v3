"""Rank re-imaged Normal B settings on a separate gun population."""

from argparse import ArgumentParser
import csv
from pathlib import Path

import numpy as np

from tools.nanoprobe_total_field.mg_match import nf, metrics, prepare

CANDIDATES = ("before", "trim", "fit-4", "fit-6", "balanced-1", "balanced-3", "balanced-5",
              "centre-1", "centre-5", "outer-1", "outer-5", "high-1", "high-4", "high-5")


def admissible(m, reference):
    return (abs(m["focus_nm"]) <= .6 and abs(m["alpha95_mrad"] - 30.) <= .5
            and m["sample_pA"] >= reference["sample_pA"])


def rank(cache, directory, scores):
    profile = nf.load_profile(nf.default_fem_profile())
    fit, lenses = prepare(profile, cache, count=65536, seed=94671)
    rows = []
    for key in CANDIDATES:
        cfg = nf.load_profile(directory / f"{key}.json")
        if cfg["current_A"] != {k: lenses[k] for k in ("C1", "C2")}:
            raise ValueError("Cannot reuse an upstream trajectory after a condenser change")
        amps = {k.partition("/")[0]: v for k, v in cfg["relay_current_A"].items()}
        amp = np.array([amps[k] for k in nf.SCALES])
        row = dict(name=key, **metrics(fit, amp))
        row["score_nm"] = float(np.sqrt(row["d50_nm"]*row["d95_nm"]))
        row["eligible"] = admissible(row, rows[0] if rows else row)
        rows.append(row)
        print(row, flush=True)
    with scores.open("x", newline="", encoding="utf8") as fp:
        writer = csv.DictWriter(fp, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print("Selected", min((r for r in rows if r["eligible"]), key=lambda r: r["score_nm"])["name"])


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    for arg in ("cache", "directory", "scores"):
        p.add_argument(arg, type=Path)
    rank(**vars(p.parse_args()))
