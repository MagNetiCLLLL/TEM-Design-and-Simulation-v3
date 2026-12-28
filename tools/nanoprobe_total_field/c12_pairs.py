"""Retrace 96 antipodal single-electron pairs for each installed C1/C2 trial."""
import argparse
from collections import Counter
import json
from pathlib import Path

from temsim.fem.probe_aberrations import check_pairs
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields

if __package__:
    from .installed_pairs import round_pairs
else:
    from installed_pairs import round_pairs


def check_plan(profile, directory):
    plan = load_profile(directory / "proposal.json")
    report = load_profile(directory / "result.json")
    mode = plan["mode"]
    if (plan != report["illumination"] or plan["field_sha256"] != report["field_sha256"]
            or plan["geometry"] != "installed" or plan.get("split") is not None
            or mode not in ("nano_probe", "nano_probe_large_angle", "micro_probe")
            or plan["round_only"] != (mode == "micro_probe")):
        raise ValueError(f"Expected a matching installed illumination plan and trace in {directory}")
    if plan["round_only"]:
        result = round_pairs(profile, plan)
    else:
        result = check_pairs(profile, *trial_fields(profile, plan))
        rows = result.pop("records")
        flagged = sorted({issue["pair"] for issue in result["issues"] if "pair" in issue})
        result["flagged_records"] = [dict(pair=i, **rows[i]) for i in flagged]
        result["endpoint_pairs"] = dict(Counter(
            a if a == b else f"{a} / {b}" for a, b in (r["endpoints"] for r in rows)))
        result["unmatched_pairs"] = sum(r["endpoints"][0] != r["endpoints"][1] for r in rows)
        result["scope"] = ("Direct inversion before the first odd field. A separate integration rotates "
                           "the launch and magnetic field together by pi. The original specimen vector "
                           "sum includes physical hexapole deflections.")
    if (result["pairs"] != 96 or sum(result["endpoint_pairs"].values()) != 96
            or result["field_sha256"] != plan["field_sha256"]):
        raise ValueError("Incomplete pair coverage or inconsistent field")
    return dict(result, mode=mode, lenses_A=plan["lenses_A"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON result file")
    parser.add_argument("trials", type=Path, nargs="+", help="Directories with proposal.json and result.json")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new result file")
    limit_worker()
    profile = load_profile(default_fem_profile())
    records = []
    for folder in args.trials:
        print("Checking", folder, flush=True)
        row = check_plan(profile, folder)
        records.append(row)
        print(row["mode"], row["endpoint_pairs"], "PASS" if row["passed"] else row["issues"], flush=True)
    passed = all(row["passed"] for row in records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(dict(schema="installed-c12-pairs-v1", passed=passed, trials=records), out,
                  allow_nan=False, indent=2)
        out.write("\n")
    if not passed:
        raise SystemExit("Review single-electron discrepancies in the report")


if __name__ == "__main__":
    main()
