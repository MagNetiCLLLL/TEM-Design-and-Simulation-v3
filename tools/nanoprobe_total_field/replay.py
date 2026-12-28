"""Retrace the Hard-Edge FEM Normal operating point or an explicit historical reference."""

import argparse
from contextlib import contextmanager
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory
import numpy as np
from temsim.fem import normal_default
from temsim.fem.profiles import load_profile as read
from temsim.fem.profiles import default_fem_profile, input_file, validate_active_fem_profile, validate_gun_handoff
from temsim.fem.ray_paths import representative_indices, write_fem_ray_paths
from temsim.fem.resources import limit_worker


@contextmanager
def transport_directory(point):
    """Assemble the verified inputs when working points share a magnetic field."""
    name = point["case"]
    files = {"source_profile": "tip-source.json", "original_source": "tip-source.npz",
             "electric_fem": "electrostatic.npz", "electrodes": "electrostatic.json",
             "geometry_recipe": "magnetic-input.json", "solution_receipt": name + ".json",
             "table_receipt": name + "-bore.json", "gun_table": name + "-gun.npz",
             "column_table": name + "-column.npz"}
    assets = {filename: input_file(point, key) for key, filename in files.items()}
    base = assets["tip-source.json"].parent
    if all(path == base / filename for filename, path in assets.items()):
        yield base
        return
    with TemporaryDirectory(prefix="temsim-fem-inputs-") as directory:
        staged = Path(directory)
        for filename, path in assets.items():
            dest = staged / filename
            try:
                dest.hardlink_to(path)
            except OSError:
                copyfile(path, dest)
        yield staged


def replay_display_paths(destination, manifest):
    """Reproduce a bounded display sample for a historical trace that retained only figures."""
    from trial import gun, column
    point = read(manifest)
    validate_gun_handoff(point)
    # Verify the source, force tables, installed geometry and archived landings before replaying.
    for key in point["assets"]:
        if key != "ray_paths":
            input_file(point, key)
    case = point["case"]
    result = read(input_file(point, "result"))
    population = result["emitted"]
    between = result["gun_exit"] - result["C2_transmitted"]
    count = min(population, 5000, max(128, int(np.ceil(64 * population / between)) if between else 128))
    with np.load(input_file(point, "specimen_data")) as landings:
        landed = landings["source_ids"]
        selected = np.union1d(np.linspace(0, population-1, count, dtype=int), representative_indices(landed, 48))
        with TemporaryDirectory(prefix="temsim-fem-display-") as temp, transport_directory(point) as base:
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


def replay(destination, manifest=None, *, legacy_reference=False, count=None, seed=None, gun_cache=None,
           tecnai=False):
    manifest = manifest or default_fem_profile()
    if tecnai and (legacy_reference or not normal_default.is_reference_profile(manifest)):
        raise ValueError("The Tecnai option belongs to the standard Normal profile")
    if not legacy_reference and normal_default.is_reference_profile(manifest):
        if __package__:
            from .illumination import run_normal, run_dual_gap
        else:
            from illumination import run_normal, run_dual_gap
        limit_worker()
        launch = run_normal if tecnai else run_dual_gap
        return launch(destination, manifest, count=normal_default.COUNT if count is None else count,
                      seed=normal_default.SEED if seed is None else seed, gun_cache=gun_cache)
    if count is not None or seed is not None or gun_cache is not None:
        raise ValueError("Only the Normal operating point accepts source sampling options")
    from trial import gun, column
    from report import summarize
    point = read(manifest)
    if point["format"] != "nanoprobe-total-field-v1":
        raise ValueError("Unsupported total-field working point")
    validate_active_fem_profile(point)
    validate_gun_handoff(point)
    for key in point["assets"]:
        input_file(point, key)
    # A new result directory prevents mixing partial trajectories from other runs.
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("A fresh destination is required for a full tip replay")
    case = point["case"]
    with transport_directory(point) as base:
        gun(case, destination, base)
        column(case, destination, base)
        summarize(case, destination, base)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--profile", type=Path, help="Verified total-field working point to retrace.")
    parser.add_argument("--count", type=int, help=f"Normal angular launches (default {normal_default.COUNT})")
    parser.add_argument("--seed", type=int, help=f"Normal angular scramble (default {normal_default.SEED})")
    parser.add_argument("--gun-cache", type=Path, help="Create or verify an optional Normal gun exit cache")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--tecnai", action="store_true",
                      help="Trace the previous shared-gap insert. Normal defaults to dual-gap B.")
    mode.add_argument("--legacy-reference", action="store_true",
                      help="Reproduce the original paired-tip archive on the uncorrected field")
    mode.add_argument("--display-only", action="store_true",
                      help="Write a display NPZ from representative historical source IDs only")
    args = parser.parse_args(argv)
    if args.display_only:
        if args.count is not None or args.seed is not None or args.gun_cache is not None:
            parser.error("Historical display paths use fixed source IDs")
        replay_display_paths(args.destination, args.profile or default_fem_profile())
    else:
        replay(args.destination, args.profile, legacy_reference=args.legacy_reference,
               count=args.count, seed=args.seed, gun_cache=args.gun_cache, tecnai=args.tecnai)


if __name__ == "__main__":
    main()
