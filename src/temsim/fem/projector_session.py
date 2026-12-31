"""Reuse only the linear insert's unit-current fields within one live GUI session."""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from zipfile import BadZipFile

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


def session_file(identity):
    """Called after verifying the actual wound/bare meshes and winding partition."""
    folder = _folder.get()
    if folder is None:
        return None
    from temsim.calculation_manifest import solver_source_identity
    from scipy import __version__ as scipy_version

    key = sha256(json.dumps((identity, solver_source_identity(), np.__version__, scipy_version),
                             allow_nan=False, sort_keys=True).encode()).hexdigest()
    return Path(folder)/("insert-"+key+".npz")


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
