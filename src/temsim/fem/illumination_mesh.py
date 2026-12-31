"""Fixed Normal B meshes. No solved potentials, ray results or drive values are staged.

The manifest digest covers canonical sorted JSON. The Netgen volume is pinned
byte-for-byte. For the axisymmetric solvers we check the actual coordinates,
ordered element indices and material partitions before numerical assembly.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.paths import project_root
from .profiles import default_fem_profile, input_file, load_profile, validate_active_fem_profile


MESH_ID = "normal-b-illumination-v1"
MESH_SHA256 = "fb8db0a8084fcd091b6109eada211af34fcb8a2b93fef375717c221322959999"
GUN_PARTITION_SHA256 = "0c47337dd1ea7af0719f5dd473c5a194bceefe36c691b8c2975a8ddb0214ef83"
SPLIT_PARTITION_SHA256 = "6d800a887db791dd1441568ad81c8e758d41d5fd4d2995d745ce2a0f9107bc78"
COLUMN_INTERPOLATION = "cartesian-taylor5-hexapole-round-flux-v3"


def _digest(data):
    raw = json.dumps(data, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def _arrays(*arrays):
    """Canonical little-endian hashes, including rank, shape, index order and coordinates."""
    h = hashlib.sha256()
    for data in arrays:
        a = np.asarray(data)
        kind = "<f8" if a.dtype.kind == "f" else "<i8"
        h.update(json.dumps([kind, a.shape]).encode())
        h.update(np.ascontiguousarray(a, dtype=kind).view(np.uint8))
    return h.hexdigest()


def lock():
    record = load_profile(project_root() / "configs/physics/fem_inputs/illumination-mesh-v1.json")
    if record["mesh_id"] != MESH_ID or _digest(record) != MESH_SHA256:
        raise ValueError("The fixed illumination mesh manifest has changed")
    return record


def _check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"Fixed Normal B {label} mesh mismatch. Restore the installed discretization.")


def fixed_rebuild(path):
    """A separately selected research profile keeps its own geometry and mesh."""
    from .normal_default import rebuild_manifest

    return Path(path).resolve() in (rebuild_manifest().resolve(), default_fem_profile().resolve())


def check_axes(r, z):
    _check(_arrays(r, z), lock()["electric"]["axes_sha256"], "electrode grid")


def check_electrodes(fixed, materials):
    if not {"relative_permittivity", "floating_conductors"} <= materials.keys():
        raise ValueError("Missing Normal B electrode material partition")
    partition = _arrays(fixed, materials["relative_permittivity"], *materials["floating_conductors"])
    _check(partition, GUN_PARTITION_SHA256, "electrode and dielectric partition")


def split_record(data, axes, *, pitch_mm=0.5, padding_mm=170.0):
    """Hash the actual P1 assembly connectivity, including the return and pole cuts."""
    from temsim.physics.nonlinear_magnetostatics import prepared_mesh

    mesh = prepared_mesh(tuple(axes[0]), tuple(axes[1]))
    return dict(
        pitch_mm=pitch_mm,
        padding_mm=padding_mm,
        shape=[len(mesh.r), len(mesh.z)],
        nodes=mesh.size,
        elements=len(mesh.triangles),
        geometry_sha256=_digest([data["sections_local_zr_mm"]["split_return"], data["packs_mm"]]),
        coordinates_sha256=_arrays(mesh.r, mesh.z),
        connectivity_sha256=_arrays(mesh.triangles, mesh.free),
    )


def electric_record(table, receipt):
    """The transport FEM stores coordinates and local clipped-element affine maps."""
    return dict(
        shape=[len(table["r"]), len(table["z"])],
        nodes=receipt["vertices"],
        elements=receipt["elements"],
        axes_sha256=_arrays(table["r"], table["z"]),
        cut_sha256=_arrays(table["cut_index"], table["lookup"], table["origin"], table["inverse"]),
    )


def gun_triangles(vertices, triangles, parents):
    return dict(nodes=len(vertices), elements=len(triangles), coordinates_sha256=_arrays(vertices),
                connectivity_sha256=_arrays(triangles, parents))


def check_gun_triangles(vertices, triangles, parents):
    """Before matrix assembly, reject changed tip cuts or diagonal/parent order."""
    _check(gun_triangles(vertices, triangles, parents), lock()["gun_triangles"], "gun triangles")


def check_transport(z, gun_step):
    from temsim.physics.joint_fem_column import POLAR_INTERPOLATION

    _check(POLAR_INTERPOLATION, COLUMN_INTERPOLATION, "column interpolation")
    _check(dict(gun_step_scale=gun_step, column_planes=len(z), column_sha256=_arrays(z)),
           lock()["transport"], "transport")


def check_split(data, axes, pitch, padding):
    from temsim.physics.condenser_geometry_study import Pack, section_permeability
    from temsim.physics.nonlinear_magnetostatics import prepared_mesh

    _check(split_record(data, axes, pitch_mm=pitch, padding_mm=padding),
           lock()["split_return"], "C1/C2 split-return")
    mesh = prepared_mesh(tuple(axes[0]), tuple(axes[1]))
    packs = [Pack(**row) for row in data["packs_mm"]]
    mu = section_permeability(data["sections_local_zr_mm"]["split_return"], packs, data["relative_permeability"])
    support = [pack.density(*mesh.centres.T) != 0 for pack in packs]
    _check(_arrays(mesh.shapes, mu(*mesh.centres.T) > 1, *support), SPLIT_PARTITION_SHA256, "C1/C2 partition")


def bore_record(table):
    return dict(shape=list(table["polar_field_T"].shape[:3]),
                axes_sha256=_arrays(table["z_m"], table["radii_m"]))


def native_record(meta, snapshot):
    recipe = snapshot["recipe"]
    geometry = hashlib.sha256(json.dumps(recipe, sort_keys=True).encode()).hexdigest()
    _check(geometry, snapshot["geometry_sha256"], "geometry")
    # A fresh capture appends the seven gun sleeves after the column. Region IDs,
    # winding order and all material geometry must still match the volume exactly.
    solids = sorted(recipe["solids"], key=lambda body: body["name"])
    return dict(
        geometry_sha256=_digest([dict(recipe, solids=solids), snapshot["region_names"]]),
        source_order=list(recipe["sources"]),
        mesh_sha256=meta["sha256"],
        nodes=meta["nodes"],
        elements=meta["cells"],
        order=2,
        material_sha256=_digest([meta["materials"], meta["named_regions"],
                                 [{k: v for k, v in lift.items() if k != "amp"} for lift in meta["lifts"]]]),
        mark_gun_mm=meta["mark_gun_mm"],
        mark_c1_mm=meta["mark_c1_mm"],
        refinement_flags=meta["refinement_flags"],
    )


def native_mesh(profile):
    """Verify the shipped tetrahedra and material labels without opening a solved field."""
    meta = load_profile(input_file(profile, "mesh_recipe"))
    snapshot = load_profile(input_file(profile, "geometry_recipe"))
    _check(native_record(meta, snapshot), lock()["magnetic"], "magnetic")
    if (meta["mesh_format"] != "netgen-gun-shield" or meta["remaining_L3_target_flags"] != 0
            or meta["resource_limited_bisection"]
            or meta["input_sha256"] != profile["assets"]["geometry_recipe"]["sha256"]
            or meta["sha256"] != profile["assets"]["mesh"]["sha256"]):
        raise ValueError("Incomplete or stale Normal B magnetic mesh")
    return input_file(profile, "mesh"), meta, snapshot


def rebuild_mesh(snapshot, amplitudes):
    """Load the mesh alone, replacing every winding load with the requested excitation."""
    record = lock()
    assets = dict(assets=record["native_files"])
    meta = load_profile(input_file(assets, "mesh_recipe"))
    _check(native_record(meta, snapshot), record["magnetic"], "3-D winding and pole geometry")
    drives = snapshot["current_A"]
    supports = record["supports"]
    unsupplied = [key for key, current in drives.items() if current and key not in supports]
    if unsupplied:
        raise ValueError("No 3-D winding support on the fixed mesh for " + ", ".join(unsupplied)
                         + ". Use the split-return C1/C2 solver for the Normal B insert.")
    # Amplitudes are intentionally absent from the mesh identity. No saved current is reused.
    sources = snapshot["recipe"]["sources"]
    blocks = [item for key in supports for item in amplitudes(key, sources[key], drives[key])]
    for row, (kind, value) in zip(meta["lifts"][1:], blocks, strict=True):
        _check(row["kind"], kind, "winding support")
        row["amp"] = value
    meta.update(winding_supports=supports, mesh_id=MESH_ID)
    return input_file(assets, "mesh"), meta


def verify_inputs(profile, *, gun_step=0.5):
    """Check actual field assets and topology before a new launch."""
    validate_active_fem_profile(profile)
    record = lock()
    _check(profile["assets"]["starting_refinement"]["sha256"], record["refinement_sha256"], "refinement")
    _, meta, _ = native_mesh(profile)
    solution = load_profile(input_file(profile, "solution_receipt"))
    if (solution["mesh_sha256"] != meta["sha256"] or solution["order"] != 2
            or profile["finite_element_order"] != 2 or profile["cells"] != meta["cells"]
            or solution["solution_sha256"] != profile["solution_sha256"]):
        raise ValueError("The magnetic solution is not bound to the fixed Normal B P2 mesh")
    receipt = load_profile(input_file(profile, "electrodes"))
    with np.load(input_file(profile, "electric_fem")) as electric:
        if (str(electric["sha"]) != receipt["request_sha256"]
                or profile["electrode_request_sha256"] != receipt["request_sha256"]
                or profile["assets"]["electric_fem"]["sha256"] != receipt["file_sha256"]):
            raise ValueError("The electrode solution is not bound to the installed request")
        _check(electric_record(electric, receipt), record["electric"], "electrostatic")
    for part in ("gun", "column"):
        with np.load(input_file(profile, part + "_table")) as table:
            _check(bore_record(table), record[part + "_bore"], part + " bore")
            if part == "column":
                from temsim.physics.fem_column_geometry import column_grid

                with np.load(input_file(profile, "original_source")) as source:
                    grid = column_grid(source["z"], profile["gun_exit_z_mm"] * .001, magnetic_z_m=table["z_m"])
                check_transport(grid, gun_step)
    return dict(mesh_id=MESH_ID, mesh_sha256=MESH_SHA256)


def verify_normal_mesh(directory, *, cold_feg=False, mg_feg=False):
    """Recompute both unit maps and reconcile a Normal B beam with its installed mesh."""
    from . import normal_default
    from .illumination import compose_field
    from .lens_scan_fields import load_bore_table
    from .split_condenser import SplitCondenser
    from .window_study import WindowStudy

    if cold_feg and mg_feg:
        raise ValueError("Choose only one Cold FEG law")
    profile = load_profile(default_fem_profile())
    identity = verify_inputs(profile)
    directory = Path(directory)
    plan = load_profile(directory / "proposal.json")
    report = normal_default.verify(
        directory, profile, dual_gap=True, emitted=plan["count"], seed=plan["seed"],
        cold_feg=cold_feg, mg_feg=mg_feg,
    )
    _check(report["column_interpolation"], COLUMN_INTERPOLATION, "applied column interpolation")
    _check(report["column_grid_nodes"], lock()["transport"]["column_planes"], "applied column")
    table = load_bore_table(profile, "column")
    split = SplitCondenser(profile, table, pitch_mm=normal_default.DUAL_PITCH_MM, return_plate=True)
    _check(split.summary(), plan["split"], "applied C1/C2")
    field = compose_field(WindowStudy(profile, table), plan["current_A"], split)
    _check(str(field["field_sha"]), plan["field_sha256"], "illumination field")
    if "mesh_lock" in plan:
        _check(plan["mesh_lock"], identity, "receipt")
    return dict(identity, field_sha256=plan["field_sha256"], receipt="recorded" if "mesh_lock" in plan
                else "independently reconstructed")
