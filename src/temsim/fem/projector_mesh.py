"""Fixed Normal B projector input grids, shared by imaging, diffraction and EELS.

The archive contains axes and signatures of the assembly order and partition.
Both magnetostatic solves still use the actual windings and iron on each run.
"""
from __future__ import annotations

from hashlib import sha256
from io import BytesIO
import json

import numpy as np

from temsim.paths import project_root


MESH_ID = "normal-b-projector-v1"
MESH_SHA256 = "25d85bf8aad03bdeba00f63cf0127c6795d7a25fae7864ae66641af16d63f732"
# Ordered permeability by triangle, then active triangles for OL, DL, IL, P1, P2.
ROUND_PARTITION_SHA256 = "4a52f9aae800d15b69f7834059de0c3c52ddcc9a029c3ce66e3240f16571c727"


def load():
    raw = (project_root() / "configs/physics/fem_inputs/projector-mesh-v1.npz").read_bytes()
    if sha256(raw).hexdigest() != MESH_SHA256:
        raise ValueError("The fixed projector mesh archive has changed")
    with np.load(BytesIO(raw), allow_pickle=False) as packet:
        data = dict(packet)
    for key in ("round", "insert"):
        data[key] = json.loads(str(data[key]))
    return data


def _arrays(*arrays):
    h = sha256()
    for a in arrays:
        kind = "<f8" if a.dtype.kind == "f" else "<i8"
        h.update(json.dumps([kind, a.shape]).encode())
        h.update(np.ascontiguousarray(a, dtype=kind))
    return h.hexdigest()


def round_record(mesh, recipe_json, names, pitch, padding):
    return dict(
        element="P1", pitch_mm=pitch, padding_mm=padding, nodes_rz=[len(mesh.r), len(mesh.z)],
        elements=len(mesh.triangles), unknowns=len(mesh.free), names=list(names),
        section_sha256=sha256(recipe_json.encode()).hexdigest(),
        axes_sha256=_arrays(mesh.r, mesh.z),
        connectivity_sha256=_arrays(mesh.triangles, mesh.free, mesh.shapes),
    )


def insert_record(mesh, bare):
    """Bind the actual Q1 order, both parity sectors and the unloaded OL reference."""
    from . import image_joint as joint
    from .image_hex_fem import design

    for key in ("r", "theta", "z", "region"):
        if not np.array_equal(getattr(mesh, key), getattr(bare, key)):
            raise ValueError("Bare and wound objective mesh partitions differ")
    if tuple(mesh.border) != joint.HP or mesh.packs != bare.packs:
        raise ValueError("Unexpected projector winding or pole interface order")
    nr, nt, nz = len(mesh.r), len(mesh.theta), len(mesh.z)
    angular = nt-1
    boundary = angular*sum(map(len, mesh.border.values()))
    anti = angular*(nr-2)*(nz-2)
    periodic = anti+nz-2
    inputs = [mesh.centres, mesh.packs, mesh.sample, mesh.auxiliary, design(),
              joint.CENTRES, joint.AUX, joint.DODECA]
    return dict(
        element="Q1", grid_r_theta_z=[nr, nt, nz], elements=(nr-1)*(nz-1)*angular,
        unknowns=anti+periodic, sample_mm=mesh.sample,
        anti=dict(names=list(joint.HP+joint.TRIMS), unknowns=anti, boundary_unknowns=boundary),
        periodic=dict(names=list(mesh.packs)+list(joint.DP), unknowns=periodic, boundary_unknowns=boundary),
        inputs_sha256=sha256(json.dumps(inputs, sort_keys=True, allow_nan=False).encode()).hexdigest(),
        axes_sha256=_arrays(mesh.r, mesh.theta, mesh.z),
        connectivity_sha256=_arrays(*(joint.meridian_cells(mesh, i)[2] for i in range(3)),
                                    *mesh.border.values()),
        partition_sha256=_arrays(mesh.region, mesh.mu, bare.mu),
    )


def _check(actual, expected, label):
    if not isinstance(actual, dict):
        raise ValueError(f"Missing fixed projector mesh for {label}")
    for key, value in expected.items():
        if actual.get(key) != value:
            raise ValueError(f"Fixed projector mesh mismatch in {label}.{key}")


def _identity(record):
    return dict(mesh_id=MESH_ID, mesh_sha256=MESH_SHA256, **record)


def verify_round(lock, mesh, recipe_json, names, pitch, padding):
    record = round_record(mesh, recipe_json, names, pitch, padding)
    _check(record, lock["round"], "round lenses")
    return _identity(record)


def verify_partition(mu, active):
    if _arrays(mu, *active) != ROUND_PARTITION_SHA256:
        raise ValueError("The fixed projector mesh iron or winding partition changed")


def verify_insert(lock, mesh, bare):
    record = insert_record(mesh, bare)
    _check(record, lock["insert"], "image corrector")
    return _identity(record)


def verify_transfer(info, record):
    """Check dimensions and actual sector DOFs, including shared interface nodes."""
    from .image_cartridge import hardware

    _check(info, dict(scale=.65, hp2_rad=.12678343, shield=True, auxiliary=True,
                      dense_fringe=True, dense_tail=True, padding_mm=800., pitch_mm=.055,
                      grid_r_theta_z=record["grid_r_theta_z"], unknowns=record["unknowns"],
                      sample_mm=record["sample_mm"], hardware=hardware(), mesh=_identity(record)), "transfer_fem")
    for sector in ("anti", "periodic"):
        _check(info.get(sector), record[sector], sector)


def verify_receipt(receipt):
    """Validate a complete Normal B projection receipt or the EELS projector subrecord."""
    lock = load()
    if not isinstance(receipt, dict):
        raise ValueError("Missing projector mesh receipt")
    field = receipt.get("field", receipt)
    if not isinstance(field, dict):
        raise ValueError("Missing projector mesh and field")
    _check(field.get("mesh"), _identity(lock["round"]), "round lenses")
    info = field.get("transfer_fem")
    verify_transfer(info, lock["insert"])
    corrector = field.get("image_insert") if "field" in receipt else receipt.get("image_corrector")
    _check(corrector, dict(joint_sha256=info.get("bore_sha256"), local_sha256=info.get("local_sha256"),
                           joint_scale=info["scale"]), "image corrector")
    _check(corrector.get("rotation_rad"), dict(HP2=info["hp2_rad"]), "pole angle")
    if not all(corrector.get(k) for k in ("joint_sha256", "local_sha256", "cartridge_A")):
        raise ValueError("Missing wound OL or joint projector solution")
    if "field" in receipt:
        _check(field, dict(section_sha256=lock["round"]["section_sha256"]), "round geometry")
        _check(field.get("post_objective"), dict(local_sha256=info["local_sha256"], hardware=info["hardware"]),
               "wound OL")
        _check(receipt.get("calibration"), dict(image_corrector=corrector), "calibration")


def compare_solution(previous, current):
    """Compare a legacy solve with a new fixed-mesh run. The old run keeps its provenance."""
    verify_receipt(current)
    if "field" not in current:
        # An older EELS relay recorded the three fields but no grid dimensions.
        for key in ("field_sha256", "currents_a", "image_corrector"):
            if previous[key] != current[key]:
                raise ValueError(f"EELS projector solution changed in {key}")
        return current["field_sha256"]
    a, b = previous["field"], current["field"]
    for key in ("basis_sha256", "radial_basis_sha256", "section_sha256"):
        if a[key] != b[key]:
            raise ValueError(f"Projector solution changed in {key}")
    for section, keys in (
        ("mesh", ("nodes_rz", "pitch_mm", "padding_mm")),
        ("transfer_fem", ("grid_r_theta_z", "unknowns", "bore_sha256", "local_sha256")),
    ):
        _check(a[section], {key: b[section][key] for key in keys}, section)
    if previous["calibration"]["currents_a"] != current["calibration"]["currents_a"]:
        raise ValueError("Projector currents changed")
    return b["radial_basis_sha256"]
