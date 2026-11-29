"""Load the 3-D gun and column transport fields of the pole-piece FEM view."""

import hashlib

import numpy as np

from temsim.joint_fem import current_total_profile, input_file, load_profile


def load_pole_piece_bore(profile, kind):
    """Reconstruct the native float64 field exactly on the archived cylindrical grid."""
    if kind not in ("gun", "column"):
        raise ValueError("Expected the gun or column magnetic field")
    directory = current_total_profile().parent
    solved = load_profile(directory / "pole-piece-field.json")
    receipt = load_profile(directory / "pole-piece-bore.json")
    if (receipt["solution_sha256"] != solved["solution_sha256"]
            or receipt["mesh_sha256"] != solved["mesh_sha256"]
            or profile["solution_sha256"] != solved["initial_solution_sha256"]):
        raise ValueError("The trajectory field and the displayed pole-piece solution differ")
    entry = receipt["tables"][kind]
    key = kind + "_table"
    if entry["base_sha256"] != profile["assets"][key]["sha256"]:
        raise ValueError(f"The reference {kind} field grid has changed")
    with np.load(input_file(profile, key), allow_pickle=False) as archived:
        table = {name: archived[name] for name in archived.files}
    if str(table["field_sha"]) != profile["solution_sha256"]:
        raise ValueError(f"The archived {kind} table belongs to another initial field")
    field = table["polar_field_T"]
    with (directory / f"pole-piece-{kind}-delta.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != entry["delta_sha256"]:
            raise ValueError(f"The {kind} field correction failed its checksum")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as compressed:
            delta = compressed["byte_xor"]
    if (field.dtype.str != "<f8" or not field.flags.c_contiguous
            or delta.dtype != np.uint8 or delta.shape != (8, field.size)):
        raise ValueError(f"The {kind} field correction does not fit its grid")
    # Group corresponding IEEE-754 bytes so that the mostly unchanged high bits compress.
    planes = field.view(np.uint8).reshape(-1, 8).T
    np.bitwise_xor(planes, delta, out=planes)
    if hashlib.sha256(field).hexdigest() != entry["field_values_sha256"]:
        raise ValueError(f"The reconstructed {kind} field differs from the native export")
    table["field_sha"] = np.asarray(solved["solution_sha256"])
    return table
