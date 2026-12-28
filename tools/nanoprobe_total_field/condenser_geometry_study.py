"""Compare isolated C1/C2 cross sections. Run with PYTHONPATH=src."""

import argparse
import json
from pathlib import Path

from temsim.fem.condenser_study import REGIONS as REGIONS, study
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    report = study(load_profile(args.profile))
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for case in report["cases"]:
        for name, result in case["results"].items():
            print(case["pitch_mm"], case["padding_mm"], name, result["native_cosine"],
                  [s["condition_number"] for s in result["transfer"]])


if __name__ == "__main__":
    main()
