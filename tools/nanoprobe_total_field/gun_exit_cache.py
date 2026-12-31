"""Cache verified gun exit ray states only, with no column paths or wave data."""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from inspect import getsource
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
from zlib import error as ZlibError

import numba
import numpy as np
import scipy

from temsim.optics import relative_crossovers as crossings
from temsim.physics import discrete_gradient, fei_tip_transport


@dataclass(frozen=True)
class GunSession:
    """Private job directory. Only this kind of cache permits automatic recovery."""
    directory: Path
    read_only: bool = False


def _json(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _digest(*values):
    """Bind each field to its shape, type, order and full binary values."""
    digest = sha256()
    for value in values:
        array = np.ascontiguousarray(value)
        if array.dtype.hasobject:
            raise ValueError("Object arrays cannot be cached")
        digest.update(_json([array.dtype.str, array.shape]).encode())
        if array.size:
            digest.update(memoryview(array).cast("B"))
    return digest.hexdigest()


def _identity(profile, solve, phase, weights, electric, magnetic, stops, exit_m, step, record, seed):
    # prepare_launches verified the files before this callback. Check actual
    # decoded fields too, including any nonuniform magnetic radial knots.
    assets = ("original_source", "source_profile", "electrodes", "electric_fem", "gun_table")
    magnetic = magnetic if isinstance(magnetic, tuple) else (magnetic,)
    code = [solve, fei_tip_transport, discrete_gradient]
    if record:
        code.extend((crossings.gun_crossover_report, crossings.axis_crossings, crossings.gun_rules))
    return _json(dict(
        schema="temsim-gun-exit-v1", versions=[np.__version__, scipy.__version__, numba.__version__],
        solver=_digest(*(getsource(obj) for obj in code)), step=step, exit_m=exit_m, record=record,
        rules=crossings.gun_rules() if record else None, seed=seed,
        assets={name: profile["assets"][name]["sha256"] for name in assets},
        source=profile["source_phase_current_sha256"], request=profile["electrode_request_sha256"],
        launches=_digest(phase, weights), electric=_digest(*electric), magnetic=_digest(*magnetic),
        stops=_digest(stops)))


def _validate(events, survivors, report, count, stop_count, exit_m, record):
    if (events.dtype != np.int32 or events.shape != (count,)
            or np.any((events < -2) | (events >= stop_count))
            or survivors.dtype != np.float64 or survivors.shape != (np.count_nonzero(events == -1), 10)
            or not np.isfinite(survivors).all()
            or not np.allclose(survivors[:, 2], exit_m, rtol=0, atol=1.e-12)
            or not (isinstance(report, dict) if record else report is None)):
        raise ValueError("Invalid gun exit states or crossover report")


def _restore(path, key, count, stop_count, exit_m, record):
    try:
        with np.load(path, allow_pickle=False) as data:
            if sorted(data.files) != ["checksum", "events", "identity", "report", "survivors"]:
                raise ValueError("Unexpected gun cache fields")
            if data["identity"].item() != key:
                raise ValueError("Gun cache identity mismatch, use a new .npz path")
            events, survivors, report = data["events"], data["survivors"], data["report"].item()
            if data["checksum"].item() != _digest(key, events, survivors, report):
                raise ValueError("Gun cache checksum mismatch")
            report = json.loads(report)
    except (BadZipFile, EOFError, TypeError, KeyError, AttributeError, ZlibError) as exc:
        raise ValueError(f"Corrupt gun cache {path}") from exc
    _validate(events, survivors, report, count, stop_count, exit_m, record)
    exits = np.full((count, 10), np.nan)
    exits[events == -1] = survivors
    print(f"Loaded verified gun exits from {path}", flush=True)
    return events, exits, report


def cached_gun(path, profile, solve, phase, weights, electric, magnetic, stops, exit_m, *, step, record, seed,
               receipt=None):
    """Reuse verified exits. Explicit .npz files are strict and never replaced."""
    managed = isinstance(path, GunSession)
    path_read_only = managed and path.read_only
    inputs = phase, weights, electric, magnetic, stops, exit_m
    key = _identity(profile, solve, *inputs, step, record, seed)
    if receipt is not None:
        receipt.update(key=key, stops=len(stops))
    if managed:
        path = path.directory / ("gun-" + sha256(key.encode()).hexdigest() + ".npz")
    else:
        path = Path(path)
        if path.suffix.lower() != ".npz":
            raise ValueError("Use a .npz file for the gun exit cache")
    try:
        if path.exists():
            return _restore(path, key, len(phase), len(stops), exit_m, record)
    except (OSError, ValueError) as exc:
        if not managed or path_read_only:
            raise
        print(f"Recomputing gun after invalid session cache: {exc}", flush=True)

    if path_read_only:
        raise ValueError("Live preview requires a verified gun exit")
    events, exits, report = solve(*inputs, record=record)
    survivors = exits[events == -1]
    _validate(events, survivors, report, len(phase), len(stops), exit_m, record)
    # Preserve the report's field order so cached and fresh JSON exports agree.
    encoded = json.dumps(report, separators=(",", ":"), allow_nan=False)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / "gun.npz"
            np.savez_compressed(staged, identity=key, events=events, survivors=survivors,
                                report=encoded, checksum=_digest(key, events, survivors, encoded))
            if managed:
                os.replace(staged, path)
            elif os.name == "nt":
                # On Windows rename fails if the target exists. POSIX rename replaces it.
                os.rename(staged, path)
            else:
                os.link(staged, path)
    except OSError as exc:
        if not managed:
            raise
        print(f"Unable to save session gun exits: {exc}", flush=True)
    else:
        print(f"Saved gun exits to {path}", flush=True)
    return events, exits, report


def _launch_key(profile, count, seed, step, mesh):
    """Bind the decoded inputs to the installation that produced the gun cache."""
    from temsim.input_io import active_archive
    if __package__:
        from .stop_session import _key as stop_key
    else:
        from stop_session import _key as stop_key
    if active_archive() is not None:
        raise ValueError("Live input handoff requires installed files")
    directory = Path(__file__).parent
    sources = ("gun_exit_cache.py", "population_trace.py", "sampling_study.py", "stop_session.py")
    # The stop key includes all installed solver sources and instrument TOMLs.
    return _digest(_json([profile, count, seed, step, np.__version__, scipy.__version__, numba.__version__]),
                   stop_key(mesh, profile["electrode_request_sha256"]),
                   *((directory / name).read_bytes() for name in sources))


_HANDOFF_ERRORS = (OSError, ValueError, TypeError, KeyError, IndexError, AttributeError, BadZipFile, EOFError, ZlibError)


def share_launch(session, profile, count, seed, step, receipt, mesh, table, weights, parents):
    """Publish the immutable angular launch inputs before aperture and field edits.

    The gun archive remains the sole source of exit states. Only the latest
    launch is kept, bounding storage independently of the number of edits.
    """
    try:
        dest = session.directory / "launch.npz"
        if dest.exists():
            return
        key = _launch_key(profile, count, seed, step, mesh["z"])
        meta = _json([key, receipt, mesh["population"]])
        fields = dict(weights=weights, parents=parents)
        fields.update(("mesh_"+k, v) for k, v in mesh.items() if k not in ("population", "gun_crossovers"))
        fields.update(("table_"+k, v) for k, v in table.items())
        with TemporaryDirectory(dir=session.directory) as temp:
            staged = Path(temp) / "launch.npz"
            np.savez(staged, meta=meta, checksum=_digest(meta, *(fields[k] for k in sorted(fields))), **fields)
            os.replace(staged, dest)
    except _HANDOFF_ERRORS:
        pass  # The ordinary verified reconstruction remains available.


def read_launch(session, profile, count, seed, step):
    """Recover only an unchanged job's inputs for the private display worker."""
    from temsim.fem.profiles import input_file, validate_active_fem_profile, validate_gun_handoff
    from temsim.gun_module_length import installed_gun_exit_mm

    try:
        with np.load(session.directory / "launch.npz", allow_pickle=False) as data:
            meta = data["meta"].item()
            key, receipt, population = json.loads(meta)
            z = data["mesh_z"]
            if key != _launch_key(profile, count, seed, step, z):
                return None
            validate_active_fem_profile(profile)
            exit_m = .001 * validate_gun_handoff(profile, editor_exit_mm=installed_gun_exit_mm())
            for name in ("original_source", "source_profile", "electric_fem", "column_table", "gun_table"):
                input_file(profile, name)
            fields = {k: data[k] for k in data.files if k not in ("meta", "checksum")}
            if data["checksum"].item() != _digest(meta, *(fields[k] for k in sorted(fields))):
                return None
        mesh = {k[5:]: v for k, v in fields.items() if k.startswith("mesh_")}
        table = {k[6:]: v for k, v in fields.items() if k.startswith("table_")}
        weights, parents = fields["weights"], fields["parents"]
        if (weights.shape != (count,) or parents.shape != (count,)
                or not np.isclose(weights.sum(), profile["source_current_uA"], rtol=1e-12, atol=0)
                or mesh["z"][0] != exit_m or str(table["field_sha"]) != profile["solution_sha256"]):
            return None
        gun = receipt["key"]
        path = session.directory / ("gun-" + sha256(gun.encode()).hexdigest() + ".npz")
        events, exits, report = _restore(path, gun, count, receipt["stops"], exit_m, True)
        entering = np.flatnonzero(events == -1)
        mesh.update(population=population, gun_crossovers=report)
        mesh["reference_factor"] = float(mesh["reference_factor"])
        print("Reusing verified column inputs for preview", flush=True)
        return mesh, table, exits[entering], entering, weights, parents
    except _HANDOFF_ERRORS:
        return None
