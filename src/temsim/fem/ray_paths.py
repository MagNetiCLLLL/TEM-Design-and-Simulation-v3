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


def _read_segment(archive, prefix=""):
    rays = FEMRayPaths(*(archive[prefix + k] for k in ("z_mm", "xy_mm", "source_ids", "groups")))
    z, xy, ids, groups = rays.z_mm, rays.xy_mm, rays.source_ids, rays.groups
    if (z.ndim != 1 or z.size < 2 or not np.isfinite(z).all() or not (np.diff(z) > 0).all()
            or ids.ndim != 1 or not ids.size or ids.dtype.kind not in "iu" or ids.min() < 0
            or np.unique(ids).size != ids.size or groups.shape != ids.shape or groups.dtype.kind not in "iu"
            or groups.min() < 0 or groups.max() > 3 or xy.shape != (len(ids), len(z), 2)
            or np.isinf(xy).any() or not np.array_equal(np.isnan(xy[..., 0]), np.isnan(xy[..., 1]))
            or not np.isfinite(xy[groups == 3]).all()):
        raise ValueError("Invalid numerical illumination trajectories")
    return rays


def load_illumination_paths(directory, result):
    """Join two measured histories at the gun exit. Legacy trials stay column-only."""
    path = Path(directory) / "paths.npz"
    digest = result.get("paths_sha256")
    with path.open("rb") as stream:
        if digest and file_digest(stream, "sha256").hexdigest() != digest:
            raise ValueError("Illumination trajectories differ from the completed trace")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            column = _read_segment(archive)
            planes = [result.get("gun_exit_z_mm", column.z_mm[0]), result.get("sample_z_mm", column.z_mm[-1])]
            if (str(archive["field_sha"]) != result["field_sha256"]
                    or not np.allclose(column.z_mm[[0, -1]], planes, atol=1.e-7, rtol=0.)):
                raise ValueError("Trajectory and measurement identities differ")
            if not any(k.startswith("gun_") for k in archive.files) and "gun_beam" not in result:
                return column
            if not digest or not {"gun_z_mm", "gun_xy_mm", "gun_source_ids", "gun_groups"} <= set(archive.files):
                raise ValueError("Incomplete or unverified emitter trajectories")
            gun = _read_segment(archive, "gun_")
    n = len(column.source_ids)
    if (abs(gun.z_mm[0]) > 1.e-9 or abs(gun.z_mm[-1] - column.z_mm[0]) > 1.e-9
            or not np.array_equal(gun.source_ids[:n], column.source_ids)
            or not np.array_equal(gun.groups[:n], column.groups)
            or not column.groups.all() or gun.groups[n:].any()
            or not np.isfinite(gun.xy_mm[:n]).all() or np.isfinite(gun.xy_mm[n:, -1]).any()
            or not np.allclose(gun.xy_mm[:n, -1], column.xy_mm[:, 0], atol=1.e-9, rtol=1.e-6)):
        raise ValueError("Gun and column trajectories do not meet at the same particle and exit plane")
    z = np.concatenate((gun.z_mm[:-1], column.z_mm))
    xy = np.full((len(gun.source_ids), len(z), 2), np.nan, dtype=np.result_type(gun.xy_mm, column.xy_mm))
    xy[:, :len(gun.z_mm)] = gun.xy_mm
    xy[:n, len(gun.z_mm)-1:] = column.xy_mm
    return FEMRayPaths(z, xy, gun.source_ids, gun.groups)


def representative_indices(indices, limit):
    return indices[np.linspace(0, len(indices) - 1, min(limit, len(indices)), dtype=int)]


def incident_lens_markers(profile, result):
    """Optical reference planes in tip coordinates, using actual split gaps where present."""
    from temsim.module_manifest import read_document

    column = read_document(input_file(profile, "column_manifest"))
    gun = read_document(input_file(profile, "gun_manifest"))
    exit_mm = profile["gun_exit_z_mm"]
    origin = exit_mm - column["ports"]["entrance"]["local_z_mm"]
    names = {"condenser_lens_1": "C1", "condenser_lens_2": "C2", "condenser_lens_3": "C3",
             "adapter_lens": "ADL", "probe_tl22_lens": "TL22", "probe_tl21_lens": "TL21",
             "probe_tl12_lens": "TL12", "mini_condenser": "Mini"}
    markers = {names[part["key"]]: origin + part["optical_reference_local_z_mm"]
               for part in column["parts"] if part["key"] in names}
    split = result.get("illumination", {}).get("split") or {}
    for i, (a, b) in enumerate(split.get("gaps_from_tip_mm", ()), 1):
        markers[f"C{i}"] = (a + b) / 2.
    for part in gun["parts"]:
        if part["key"] == "feg_electrostatic_lens":
            markers["Gun lens"] = part["optical_reference_local_z_mm"]
    markers["Tip"] = 0.
    markers["Gun exit"] = exit_mm
    return sorted((z, name) for name, z in markers.items())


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
