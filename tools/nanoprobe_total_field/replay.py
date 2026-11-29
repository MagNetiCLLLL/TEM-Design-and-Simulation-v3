"""Retrace a saved total-field case with diametric pairs from its immutable tip seeds."""

from common import read
import argparse
from pathlib import Path
from trial import gun, column
from report import summarize
from temsim.joint_fem import current_total_profile, input_file, validate_gun_handoff


def replay(destination, manifest=None):
    if manifest is None:
        manifest = current_total_profile()
    point = read(manifest)
    if point["format"] != "nanoprobe-total-field-v1":
        raise ValueError("Unsupported total-field working point")
    validate_gun_handoff(point)
    for key in point["assets"]:
        input_file(point, key)
    # A new result directory prevents mixing partial trajectories from other runs.
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("A fresh destination is required for a full tip replay")
    case = point["case"]
    base = input_file(point, "source_profile").parent
    gun(case, destination, base)
    column(case, destination, base)
    summarize(case, destination, base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--profile", type=Path, help="Verified total-field working point to retrace.")
    args = parser.parse_args()
    replay(args.destination, args.profile)
