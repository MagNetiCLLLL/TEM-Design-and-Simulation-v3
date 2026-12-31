"""Session-scoped FEM unit fields and synthetic chief-ring statistics."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np

_folder = ContextVar("fem_projector_session", default=None)


@contextmanager
def local_basis(folder):
    """Only the projector worker opts into its owner's private temporary directory."""
    token = _folder.set(folder)
    try:
        yield
    finally:
        _folder.reset(token)


def active():
    return _folder.get() is not None


def session_file(identity, *, kind="insert"):
    """Called after verifying the actual wound/bare meshes and winding partition."""
    folder = _folder.get()
    if folder is None:
        return None
    from temsim.calculation_manifest import solver_source_identity
    from scipy import __version__ as scipy_version

    key = sha256(json.dumps((identity, solver_source_identity(), np.__version__, scipy_version),
                             allow_nan=False, sort_keys=True).encode()).hexdigest()
    return Path(folder)/(kind+"-"+key+".npz")


def read_round(path, shape):
    """Read a potential matrix for residual testing on the newly assembled system."""
    if path is None:
        return None
    try:
        with path.open("rb") as source, np.load(source, allow_pickle=False) as packet:
            solution = packet["solution"]
            if (solution.dtype == np.float64 and solution.shape == shape
                    and packet["key"].item() == path.stem
                    and packet["digest"].item() == sha256(np.ascontiguousarray(solution)).hexdigest()
                    and np.isfinite(solution).all()):
                return solution
    except (KeyError, TypeError, ValueError, OSError, BadZipFile, EOFError, IndexError, ZlibError):
        pass
    return None


def write_round(path, solution):
    """Publish all five unit loads together, without serializing the sparse solver."""
    if path is None:
        return
    try:
        with TemporaryDirectory(dir=path.parent) as folder:
            staged = Path(folder) / "round.npz"
            np.savez(staged, key=path.stem, solution=solution,
                     digest=sha256(np.ascontiguousarray(solution)).hexdigest())
            staged.replace(path)
    except (OSError, TypeError, ValueError):
        pass  # A session write must never invalidate a verified field.


def read_basis(path, lock):
    if path is None:
        return None
    from . import image_bore, image_cartridge, image_joint, projector_mesh

    try:
        payload = path.read_bytes()
        if sha256(payload).hexdigest() != path.with_suffix(".sha256").read_text(encoding="ascii"):
            return None
        with np.load(BytesIO(payload), allow_pickle=False) as packet:
            info = json.loads(str(packet["metadata"]))
            fields = {k: packet[k] for k in ("names", "z_mm", "bz_T_A", "g3_T_mm2_A", "g6_T_mm5_A")}
            local = {k: packet[k] for k in ("offset_mm", "coils", "main", "bare", "round_bz", "dp_bz")}
        projector_mesh.verify_transfer(info, lock["insert"])
        if (tuple(fields["names"]) != image_joint.NAMES+image_joint.TRIMS
                or info["bore_sha256"] != image_bore.field_digest(fields)
                or info["local_sha256"] != image_cartridge.local_digest(local)):
            return None
        print("Reusing verified joint 3D projector unit fields", flush=True)
        return fields, info, local
    except (KeyError, TypeError, ValueError, OSError, BadZipFile, EOFError, IndexError, BufferError):
        return None


def write_basis(path, fields, info, local):
    if path is None:
        return
    try:
        data = BytesIO()
        np.savez(data, metadata=json.dumps(info, allow_nan=False), **fields, **local)
        payload = data.getbuffer()
        # An interrupted write can only cause a miss. No pickle or solver
        # objects are serialized and there are no incident or detector arrays.
        path.write_bytes(payload)
        path.with_suffix(".sha256").write_text(sha256(payload).hexdigest(), encoding="ascii")
    except (OSError, TypeError, ValueError):
        pass  # A disposable optimization must not invalidate a complete solve.


def diffraction_cache(tracer, receipt):
    """Reuse only on-axis synthetic chief statistics for a fixed transfer map.

    Hash the physical field samples, multipoles, transport nodes and stops,
    independent of any new electron population or its finite-source survey.
    """
    if _folder.get() is None:
        return None, {}
    from .projection_state import freeze_projection

    try:
        digest = sha256()
        for a in (*tracer.field_samples, tracer.hexes, tracer.z, tracer.radii, tracer.owners):
            if a is None:
                return None, {}
            digest.update(str((a.shape, a.dtype)).encode())
            digest.update(np.ascontiguousarray(a))
        key = dict(relay=freeze_projection(receipt), field=digest.hexdigest(),
                   zoom=receipt["calibration"]["diffraction_zoom"])
        session = session_file(key)
        path = session.with_name("rings-" + session.stem + ".json")
    except (ValueError, TypeError, KeyError, OSError, AttributeError):
        return None, {}
    try:
        payload = path.read_bytes()
        if sha256(payload).hexdigest() == path.with_suffix(".sha256").read_text(encoding="ascii"):
            return path, {row["angle_mrad"]: row for row in json.loads(payload)}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return path, {}


def save_diffraction_rings(path, rings):
    if path is None:
        return
    try:
        payload = json.dumps(list(rings.values()), allow_nan=False).encode()
        path.write_bytes(payload)
        path.with_suffix(".sha256").write_text(sha256(payload).hexdigest(), encoding="ascii")
    except (OSError, TypeError, ValueError):
        pass
