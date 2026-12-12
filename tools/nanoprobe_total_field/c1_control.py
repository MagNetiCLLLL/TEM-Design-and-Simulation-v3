"""Build a matched C1 aperture control from a completed Nanoprobe magnetic solve.

Supply the solver output directory containing the two *-native.npz tables. They
are checked against the working point before use and need not ship with the GUI.
Only the foil opening changes. Re-solve electrostatics, trace from the original
tip, validate the field on the new survivors, and publish a compact checkpoint.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

from native_paths import ROOT
from rebuild import prepare_drives
from temsim.fem.profiles import (default_fem_profile, input_file, load_profile,
                              validate_active_fem_profile, validate_gun_handoff)

SHARED_ASSETS = (
    "mesh", "geometry_recipe", "solution", "solution_receipt", "gun_table", "column_table",
    "table_receipt", "winding_basis", "field_section", "field_section_receipt",
)


def _write(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare(point, native, work, diameter):
    table = validate_active_fem_profile(point)
    validate_gun_handoff(point)
    if point["case"] != "magnetic2-p2":
        raise ValueError("The C1 control requires a level 2, order 2 field.")
    excitation, _ = prepare_drives(point, {"c1_aperture_um": diameter})
    nominal = load_profile(input_file(point, "excitation"))
    if excitation == nominal or excitation != dict(nominal, c1_aperture_diameter_um=diameter):
        raise ValueError("Only the C1 diameter may change between the paired runs.")
    for key in SHARED_ASSETS:
        path = input_file(point, key)
        copyfile(path, work / path.name)
    for kind in ("column", "gun"):
        path = native / f"{point['case']}-{kind}-native.npz"
        if _sha(path) != table["hard_edge_lens"][kind + "_native_sha256"]:
            raise ValueError(f"Wrong native {kind} table for this solution.")
        copyfile(path, work / path.name)

    # The magnetic mesh receipt covers the entire excitation file, including
    # the nonmagnetic foil. Preserve the original digest alongside the new one.
    mesh = load_profile(input_file(point, "mesh_recipe"))
    if (mesh["excitation_sha256"] != point["assets"]["excitation"]["sha256"]
            or mesh["input_sha256"] != point["assets"]["geometry_recipe"]["sha256"]
            or mesh["sha256"] != point["assets"]["mesh"]["sha256"]
            or load_profile(work / "magnetic-input.json")["current_A"] != excitation["static_currents_A"]):
        raise ValueError("The magnetic mesh, geometry and winding currents do not match.")
    _write(work / "excitation.json", excitation)
    mesh["shared_magnetic_excitation_sha256"] = mesh["excitation_sha256"]
    mesh["excitation_sha256"] = _sha(work / "excitation.json")
    _write(work / "mesh2.json", mesh)


def publish(point, work, destination):
    """Share only verified inputs. Every trajectory and landing stays local to this run."""
    control = load_profile(work / "working-point.json")
    if (control["solution_sha256"] != point["solution_sha256"]
            or control["current_A"] != point["current_A"]
            or control["source_phase_current_sha256"] != point["source_phase_current_sha256"]
            or control["electrode_request_sha256"] == point["electrode_request_sha256"]):
        raise ValueError("The C1 run does not match the base working point.")
    destination.mkdir(parents=True, exist_ok=False)
    control["name"] = "C1 aperture control"
    for key, entry in control["assets"].items():
        path = input_file(control, key)
        if key in SHARED_ASSETS or key == "original_source":
            if entry["sha256"] != point["assets"][key]["sha256"]:
                raise ValueError(f"The shared {key} changed during the C1 run.")
            entry.update(point["assets"][key])
        elif path.parent == work:
            target = destination / path.name
            copyfile(path, target)
            entry["path"] = (target.relative_to(ROOT) if target.is_relative_to(ROOT) else target).as_posix()
    for key in control["assets"]:
        input_file(control, key)
    validate_active_fem_profile(control)
    validate_gun_handoff(control)
    _write(destination / "working-point.json", control)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="Directory containing the original native bore tables")
    parser.add_argument("destination", type=Path, help="New directory for the packaged C1 control")
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--diameter-um", type=float, default=300.)
    args = parser.parse_args()
    if args.destination.exists():
        parser.error("Choose a new destination.")
    point = load_profile(args.profile)
    with TemporaryDirectory(prefix="c1-aperture-") as directory:
        work = Path(directory)
        prepare(point, args.native, work, args.diameter_um)
        env = dict(os.environ, TEMSIM_V3_ROOT=str(ROOT),
                   TEMSIM_NANOPROBE_FEM_PROFILE=str(args.profile.resolve()),
                   TEMSIM_NANOPROBE_FEM_OUTPUT=str(work))
        case = point["case"]
        for name, *argv in (("electric", "--c1-aperture-um", str(args.diameter_um)),
                            ("trial", "gun", case), ("trial", "column", case),
                            ("report", case), ("field_check", "2", "2"), ("checkpoint", case)):
            tool = Path(__file__).resolve().with_name(name + ".py")
            subprocess.run([sys.executable, str(tool), *argv], env=env, cwd=work, check=True)
        publish(point, work, args.destination.resolve())


if __name__ == "__main__":
    main()
