"""Retrace a saved total-field case with diametric pairs from its immutable tip seeds."""

from common import read
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
from trial import gun, column
from report import summarize
from temsim.joint_fem import current_total_profile, input_file, validate_gun_handoff
from temsim.fem_ray_paths import representative_indices, write_fem_ray_paths


def replay_display_paths(destination, manifest):
    """Reproduce a bounded display sample for a historical trace that retained only figures."""
    point = read(manifest)
    validate_gun_handoff(point)
    # Verify the source, force tables, installed geometry and archived landings before replaying.
    for key in point["assets"]:
        if key != "ray_paths":
            input_file(point, key)
    case = point["case"]
    base = input_file(point, "source_profile").parent
    result = read(input_file(point, "result"))
    population = result["emitted"]
    between = result["gun_exit"] - result["C2_transmitted"]
    count = min(population, 5000, max(128, int(np.ceil(64 * population / between)) if between else 128))
    with np.load(input_file(point, "specimen_data")) as landings:
        landed = landings["source_ids"]
        selected = np.union1d(np.linspace(0, population-1, count, dtype=int), representative_indices(landed, 48))
        with TemporaryDirectory(prefix="temsim-fem-display-") as temp:
            partial = Path(temp)
            gun(case, partial, base, source_ids=selected)
            column(case, partial, base)
            with np.load(partial / f"{case}-tip.npz") as tip, np.load(partial / f"{case}-trace.npz") as trace:
                reached = trace["loss"] == -1
                mask = np.isin(landed, selected)
                np.testing.assert_array_equal(selected[trace["ids"][reached]], landed[mask])
                np.testing.assert_allclose(trace["end"][reached, :2] * 1e6, landings["xy_um"][mask],
                                           rtol=1e-7, atol=1e-8)
                write_fem_ray_paths(destination, tip, trace)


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
    parser.add_argument("--display-only", action="store_true",
                        help="Write a numerical display NPZ by replaying representative original source IDs.")
    args = parser.parse_args()
    if args.display_only:
        replay_display_paths(args.destination, args.profile or current_total_profile())
    else:
        replay(args.destination, args.profile)
