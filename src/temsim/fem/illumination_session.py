"""Session-local axial unit fields for the installed linear B condenser."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile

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
