"""Versioned operating mesh for the joint 3D Si EELS instrument."""

from __future__ import annotations

from hashlib import sha256
from io import BytesIO

from temsim.paths import project_root


MESH_SHA256 = "37576c8d4df3d55a2f8a9639c33f0168c4dac13882b0377d41915b2675a8c40f"
FIXED_METADATA = dict(
    mesh_id="eels-3d-fixed-v1",
    mesh_sha256=MESH_SHA256,
    scale=2,
    section_scale=2.0,
    transverse_nodes=1249,
    observation_planes=321,
    subdivisions=4096,
    nodes=400929,
    elements=714880,
    blas_threads=3,
)


def is_fixed(meta):
    """Check provenance for display. Reused field arrays are also checked below."""
    return all(meta.get(key) == value for key, value in FIXED_METADATA.items())


def fixed_column(column):
    """Identify the two upstream mesh locks without opening any beam histories."""
    from . import illumination_mesh, projector_mesh

    if column.get("schema") != "normal-b-eels-column-v2":
        return False
    illumination = column.get("illumination_mesh", {})
    projection = column.get("projector", {})
    return (
        illumination.get("mesh_id") == illumination_mesh.MESH_ID
        and illumination.get("mesh_sha256") == illumination_mesh.MESH_SHA256
        and illumination.get("field_sha256") == column.get("illumination_sha256")
        and bool(column.get("illumination_sha256"))
        and all(
            part.get("mesh_id") == projector_mesh.MESH_ID
            and part.get("mesh_sha256") == projector_mesh.MESH_SHA256
            for part in (projection.get("mesh", {}), projection.get("transfer_fem", {}).get("mesh", {}))
        )
    )


def load():
    """Read geometry, connectivity and interpolation weights, never magnetic fields."""
    import numpy as np
    from .eels_magnets import inputs_sha256

    path = project_root() / "configs/physics/fem_inputs/eels-mesh-v1.npz"
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != MESH_SHA256:
        raise ValueError("The installed EELS mesh changed. Restore the original fixed mesh.")
    with np.load(BytesIO(raw), allow_pickle=False) as packet:
        mesh = dict(packet)
    if str(mesh["inputs_sha256"]) != inputs_sha256():
        raise ValueError("EELS geometry or magnetic inputs changed. The fixed mesh is incompatible.")
    return mesh


def verify(meta, data):
    """Reject a different discretization even if its node and element counts match."""
    import numpy as np

    if not is_fixed(meta):
        raise ValueError("Expected the fixed 3D EELS mesh. Rebuild the field for this instrument.")
    mesh = load()
    for key in ("points", "triangles", "s"):
        if key not in data or data[key].dtype != mesh[key].dtype or not np.array_equal(data[key], mesh[key]):
            raise ValueError(f"Field archive differs from the fixed EELS mesh in {key}")
    if (
        meta.get("radius_mm") != float(mesh["radius"])
        or meta["subdivisions"] != 2 ** int(mesh["levels"])
        or not np.array_equal(data.get("free"), mesh["points"][:, 1] > 1.0e-8)
    ):
        raise ValueError("Field archive differs from the fixed EELS mesh geometry or boundary conditions")


def interpolate(potential):
    """Interpolate the fresh FE solution with the fixed exterior vacuum stencil."""
    mesh = load()
    return (mesh["weights"][..., None] * potential[mesh["vertices"]]).sum(axis=2)
