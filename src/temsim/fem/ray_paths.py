"""Numerical display rays from a particular total-field FEM trace, in tip coordinates."""

from dataclasses import dataclass
from hashlib import file_digest
from pathlib import Path

import numpy as np

from temsim.fem.profiles import TIP_PAIR_SCHEMA, input_file, load_profile


@dataclass(frozen=True)
class FEMRayPaths:
    z_mm: np.ndarray
    xy_mm: np.ndarray
    source_ids: np.ndarray
    # 0 intercepted in gun, 1 intercepted by C2 exit, 2 intercepted downstream, 3 at specimen.
    groups: np.ndarray


def representative_indices(indices, limit):
    return indices[np.linspace(0, len(indices) - 1, min(limit, len(indices)), dtype=int)]


def _identity(archive):
    return tuple(str(archive[key]) for key in ("field_sha", "electric_sha", "source_sha", "source_sampling"))


def _sample(tip, column):
    identity = _identity(tip)
    if _identity(column) != identity:
        raise ValueError("The gun and column trajectories belong to different field or source solutions")
    events, ids, loss = tip["events"], column["ids"], column["loss"]
    if not np.array_equal(ids, np.flatnonzero(events == -1)) or loss.shape != ids.shape:
        raise ValueError("FEM column entrance rays do not match gun survivors")
    group = np.zeros(len(events), dtype=np.uint8)
    group[ids] = np.where(loss == -1, 3, np.where(loss > int(column["last_foil"]), 2, 1))
    # The same four interception classes and quotas as the FEM trace report.
    rows = np.sort(np.concatenate([representative_indices(np.flatnonzero(group == i), n)
                                   for i, n in enumerate((36, 52, 76, 48))]))
    gun_z, column_z = tip["z"], column["z"]
    if not np.isclose(gun_z[-1], column_z[0], atol=1e-12, rtol=0):
        raise ValueError("The gun and column recording planes do not meet")
    gun_xy = tip["paths"][rows]
    xy = np.full((len(rows), len(gun_z) - 1 + len(column_z), 2), np.nan, dtype=np.float32)
    xy[:, :len(gun_z)] = gun_xy
    downstream = events[rows] == -1
    if downstream.any():
        xy[downstream, len(gun_z)-1:] = column["xy"][np.searchsorted(ids, rows[downstream])]
    source_ids = tip["source_ids"][rows] if "source_ids" in tip else rows
    return FEMRayPaths(np.r_[gun_z[:-1], column_z] * 1000, xy * 1000, source_ids, group[rows])


def write_fem_ray_paths(path, tip, column):
    """Write just the representative paths, with the identity of the originating trace."""
    rays = _sample(tip, column)
    field, electric, source, sampling = _identity(tip)
    np.savez_compressed(path, z_mm=rays.z_mm, xy_mm=rays.xy_mm, source_ids=rays.source_ids, groups=rays.groups,
                        field_sha=field, electric_sha=electric, source_sha=source, source_sampling=sampling)


def _check_profile(archive, profile, result):
    if result.get("source_sampling") != TIP_PAIR_SCHEMA:
        raise ValueError("This FEM result predates the paired tip source. Retrace the particles to produce display paths.")
    field, electric, source, sampling = _identity(archive)
    if (field != profile["solution_sha256"] or electric != profile["electrode_request_sha256"]
            or field != result["field_sha256"] or electric != result["electrode_request_sha256"]
            or sampling != TIP_PAIR_SCHEMA or result.get("emitted") != profile["source_count"]
            or len(source) != 64 or source != result.get("source_phase_current_sha256")
            or source != profile.get("source_phase_current_sha256", source)):
        raise ValueError("Display rays belong to a different FEM field, electrode request or tip source")


def load_fem_ray_paths(profile, output=None):
    """Load hash-checked display paths, or extract them from an older complete local trace."""
    case = profile["case"]
    report = input_file(profile, "result") if output is None else Path(output) / f"{case}-result.json"
    result = load_profile(report)
    path = report.with_name(f"{case}-ray-paths.npz")
    packaged = output is None and "ray_paths" in profile["assets"]
    if packaged or "ray_paths_sha256" in result:
        if packaged:
            path = input_file(profile, "ray_paths")
        if "ray_paths_sha256" in result:
            with path.open("rb") as stream:
                if file_digest(stream, "sha256").hexdigest() != result["ray_paths_sha256"]:
                    raise ValueError("Numerical ray paths differ from the completed FEM replay")
        with np.load(path, allow_pickle=False) as data:
            _check_profile(data, profile, result)
            rays = FEMRayPaths(*(data[key] for key in ("z_mm", "xy_mm", "source_ids", "groups")))
    else:
        tip_path = path.with_name(f"{case}-tip.npz")
        column_path = path.with_name(f"{case}-trace.npz")
        if not tip_path.is_file() or not column_path.is_file():
            raise ValueError("This working point has no numerical display paths. Retrace the particles to produce them.")
        with np.load(tip_path, allow_pickle=False) as tip, np.load(column_path, allow_pickle=False) as column:
            _check_profile(tip, profile, result)
            if len(tip["events"]) != profile["source_count"] or "source_ids" in tip:
                raise ValueError("Expected a complete FEM replay")
            rays = _sample(tip, column)
    z, xy, ids, groups = rays.z_mm, rays.xy_mm, rays.source_ids, rays.groups
    if (z.ndim != 1 or z.size < 2 or not np.isfinite(z).all() or not (np.diff(z) > 0).all()
            or ids.ndim != 1 or ids.size == 0 or ids.dtype.kind not in "iu"
            or len(np.unique(ids)) != len(ids) or ids.min() < 0 or ids.max() >= profile["source_count"]
            or xy.shape != (len(ids), len(z), 2) or groups.shape != ids.shape or groups.dtype.kind not in "iu"
            or groups.min() < 0 or groups.max() > 3 or np.isinf(xy).any()
            or not np.array_equal(np.isnan(xy[..., 0]), np.isnan(xy[..., 1]))
            or not np.isclose(z[-1], profile["specimen_upper_surface_z_mm"], atol=1e-7, rtol=0)):
        raise ValueError("Invalid numerical FEM display trajectories")
    return rays
