"""Export the solved pole-piece field on the same 3-D grids used for electron transport."""

import argparse
import hashlib
import json
import os
from pathlib import Path
from shutil import copyfile
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np

import native_paths  # Set up imports when launched from an installed tools directory.
from temsim.joint_fem import current_total_profile, input_file, load_profile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def export_tables(work, profile, directory):
    solved = load_profile(directory / "pole-piece-field.json")
    source = directory / "pole-piece-field.sol"
    if (digest(source) != solved["solution_sha256"] or solved["order"] != 2
            or solved["initial_solution_sha256"] != profile["solution_sha256"]):
        raise ValueError("Unexpected pole-piece magnetostatic solution")
    for key in ("geometry_recipe", "mesh_recipe", "mesh", "excitation"):
        path = input_file(profile, key)
        copyfile(path, work / path.name)
    if (digest(work / "mesh2.vol.gz") != solved["mesh_sha256"]
            or digest(work / "excitation.json") != solved["excitation_sha256"]
            or load_profile(work / "magnetic-input.json")["geometry_sha256"] != solved["geometry_sha256"]):
        raise ValueError("Mesh, excitation and CAD must match the pole-piece solution")
    copyfile(source, work / "magnetic2-p2.sol")
    copyfile(directory / "pole-piece-field.json", work / "magnetic2-p2.json")
    env = dict(os.environ, TEMSIM_NANOPROBE_FEM_OUTPUT=str(work),
               TEMSIM_NANOPROBE_FEM_PROFILE=str(current_total_profile()))
    subprocess.run([sys.executable, str(Path(__file__).with_name("bore.py")), "2", "2"], env=env, check=True)


def pack_tables(work, profile, directory, destination):
    solved = load_profile(directory / "pole-piece-field.json")
    native = load_profile(work / "magnetic2-p2-bore.json")
    if native["solution_sha256"] != solved["solution_sha256"]:
        raise ValueError("Native bore export does not belong to the pole-piece solve")
    entries = {}
    with TemporaryDirectory(dir=destination) as staging:
        stage = Path(staging)
        for kind in ("gun", "column"):
            key = kind + "_table"
            fresh = work / f"magnetic2-p2-{kind}.npz"
            if digest(fresh) != native[key + "_sha256"]:
                raise ValueError(f"Native {kind} table checksum mismatch")
            with (np.load(input_file(profile, key), allow_pickle=False) as base,
                  np.load(fresh, allow_pickle=False) as new):
                if (str(base["field_sha"]) != profile["solution_sha256"]
                        or str(new["field_sha"]) != solved["solution_sha256"]
                        or set(base.files) != set(new.files)):
                    raise ValueError(f"Unexpected magnetic {kind} table")
                for axis in set(base.files) - {"field_sha", "polar_field_T"}:
                    np.testing.assert_array_equal(new[axis], base[axis], strict=True)
                before, after = base["polar_field_T"], new["polar_field_T"]
            if (before.shape != after.shape or before.dtype.str != "<f8" or after.dtype != before.dtype
                    or not np.isfinite(after).all() or not after.flags.c_contiguous):
                raise ValueError(f"Unexpected magnetic {kind} field dimensions or values")
            delta = np.bitwise_xor(before.view(np.uint8), after.view(np.uint8))
            out = stage / f"pole-piece-{kind}-delta.npz"
            np.savez_compressed(out, byte_xor=np.ascontiguousarray(delta.reshape(-1, 8).T))
            entries[kind] = dict(base_sha256=profile["assets"][key]["sha256"], delta_sha256=digest(out),
                                 field_values_sha256=hashlib.sha256(after).hexdigest())
        metadata = dict(native, mesh_sha256=solved["mesh_sha256"], tables=entries)
        receipt = stage / "pole-piece-bore.json"
        receipt.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for kind in entries:
            delta = stage / f"pole-piece-{kind}-delta.npz"
            delta.replace(destination / delta.name)
        receipt.replace(destination / receipt.name)


def main():
    profile_path = current_total_profile()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=profile_path.parent)
    destination = parser.parse_args().output_directory.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    profile = load_profile(profile_path)
    with TemporaryDirectory() as working:
        work = Path(working)
        export_tables(work, profile, profile_path.parent)
        pack_tables(work, profile, profile_path.parent, destination)


if __name__ == "__main__":
    main()
