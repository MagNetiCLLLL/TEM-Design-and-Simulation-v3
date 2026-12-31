"""Session-local unit fields and verified winding tables for B illumination."""

from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np
import scipy

from .illumination_mesh import MESH_SHA256, SPLIT_PARTITION_SHA256, _arrays


@dataclass(frozen=True)
class _AxialMap:
    r_m: np.ndarray
    z_m: np.ndarray
    bz_t: np.ndarray
    relative_residual: float


def _key(axes, section, packs, mu_r):
    from temsim.calculation_manifest import solver_source_identity
    identity = (MESH_SHA256, SPLIT_PARTITION_SHA256, _arrays(*axes), section,
                [asdict(p) for p in packs], mu_r, solver_source_identity(),
                np.__version__, scipy.__version__)
    return sha256(json.dumps(identity, allow_nan=False, sort_keys=True).encode()).hexdigest()


def _winding_digest(identity, fields):
    # Bind the exact decoded data to its verified source and winding names.
    digest = sha256(identity.encode())
    for name, field in fields.items():
        digest.update(json.dumps((name, field.shape, field.dtype.str)).encode())
        digest.update(np.ascontiguousarray(field).view(np.uint8))
    return digest.hexdigest()


@contextmanager
def winding_basis(folder, source, identity, names):
    """Avoid repeatedly inflating the same immutable column data in one GUI session.

    The caller has already checked the source archive checksum and still
    verifies its window supports and reconstruction of the full bore table.
    """
    if folder is None:
        with np.load(source, allow_pickle=False) as basis:
            yield basis
        return
    path = Path(folder) / ("windings-" + identity + ".npz")
    try:
        with path.open("rb") as stream, np.load(stream, allow_pickle=False) as packet:
            fields = {name: packet[name] for name in names}
            valid = packet["checksum"].item() == _winding_digest(identity, fields)
    except (OSError, TypeError, ValueError, KeyError, BadZipFile, EOFError, IndexError, ZlibError):
        valid = False
    if valid:
        yield fields
        return
    with np.load(source, allow_pickle=False) as basis:
        fields = {name: basis[name] for name in names if name in basis}
    yield fields
    # Publish only if every winding passed validation. An interrupt should
    # leave any concurrent reader with a complete file or no file.
    try:
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / "basis.npz"
            np.savez(staged, checksum=_winding_digest(identity, fields), **fields)
            staged.replace(path)
    except (OSError, ValueError, TypeError):
        pass


def split_maps(folder, axes, section, packs, mu_r, solve):
    """Called only after the split mesh and material partition are verified.

    Reuse Bz for each 1 A solve. The two currents, windowing, interpolation,
    radial flux, emitted particles and all trajectories are reapplied afresh.
    """
    key = _key(axes, section, packs, mu_r)
    path = Path(folder) / ("split-" + key + ".npz")
    try:
        with np.load(path, allow_pickle=False) as data:
            bz, residuals = data["bz"], data["residuals"]
            if (bz.shape == (2, len(axes[0]), len(axes[1])) and bz.dtype == np.float64
                    and residuals.shape == (2,) and residuals.dtype == np.float64
                    and np.all((residuals >= 0.) & (residuals < 1.e-7))
                    and np.isfinite(bz).all() and data["identity"].item() == key
                    and data["checksum"].item() == _arrays(bz, residuals)):
                print("Reusing verified C1/C2 unit fields", flush=True)
                return tuple(_AxialMap(*axes, field, float(res)) for field, res in zip(bz, residuals))
    except (OSError, TypeError, ValueError, BadZipFile, EOFError, KeyError, IndexError):
        pass
    maps = solve(axes, section, packs, mu_r)
    bz = np.stack([item.bz_t for item in maps])
    residuals = np.array([item.relative_residual for item in maps])
    try:
        np.savez(path, bz=bz, residuals=residuals, identity=key, checksum=_arrays(bz, residuals))
    except OSError:
        pass  # A missing or interrupted cache is retried from the physical inputs.
    return maps
