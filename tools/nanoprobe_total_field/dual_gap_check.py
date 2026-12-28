"""Recompute B, the no-return control and the previous single-gap condenser."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tomllib

import numpy as np

from temsim.cad.condenser_design import build_condenser
from temsim.fem.dual_gap_check import BASE, CONTROL, DESIGN, contact_check, verify
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker


def generate(destination):
    from temsim.fem.dual_gap_plots import draw
    destination.mkdir(parents=True, exist_ok=True)
    for name in ("controls.json", "contact.json", "axis.csv", "section.png", "response.png", "flux.png"):
        if (destination/name).exists():
            raise FileExistsError(destination/name)
    profile = load_profile(default_fem_profile())
    result, data, z, curves, fields = verify(profile)
    with input_file(profile, "column_manifest").open("rb") as stream:
        cases, _ = build_condenser(tomllib.load(stream), data)
    draw(destination, result, cases, z, curves, fields[DESIGN])
    (destination/"contact.json").write_text(json.dumps(contact_check(profile), indent=2, allow_nan=False)+"\n",
                                            encoding="utf-8")
    np.savetxt(destination/"axis.csv", np.vstack((z, curves[BASE], curves[CONTROL], curves[DESIGN])).T,
               delimiter=",", comments="", fmt="%.11g",
               header="local_z_mm,tecnai_C1_mT_per_A,tecnai_C2_mT_per_A,no_plate_C1_mT_per_A,"
                      "no_plate_C2_mT_per_A,B_C1_mT_per_A,B_C2_mT_per_A")
    (destination/"controls.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n",
                                             encoding="utf-8")
    print("Centre-field control", result["status"], result["holdout"])
    if result["status"] != "PASS":
        raise RuntimeError("Check independent control limits in controls.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    generate(args.output)
