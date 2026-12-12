"""Cache verified gun exit ray states only, with no column paths or wave data."""
from __future__ import annotations

from hashlib import sha256
from inspect import getsource
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numba
import numpy as np
import scipy

from temsim.optics import relative_crossovers as crossings
from temsim.physics import discrete_gradient, fei_tip_transport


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


def cached_gun(path, profile, solve, phase, weights, electric, magnetic, stops, exit_m, *, step, record, seed):
    """Fail on an incompatible cache and publish new files without replacement."""
    path = Path(path)
    if path.suffix.lower() != ".npz":
        raise ValueError("Use a .npz file for the gun exit cache")
    inputs = phase, weights, electric, magnetic, stops, exit_m
    key = _identity(profile, solve, *inputs, step, record, seed)
    if path.exists():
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
        except (BadZipFile, EOFError, TypeError, KeyError, AttributeError) as exc:
            raise ValueError(f"Corrupt gun cache {path}") from exc
        _validate(events, survivors, report, len(phase), len(stops), exit_m, record)
        exits = np.full((len(phase), 10), np.nan)
        exits[events == -1] = survivors
        print(f"Loaded verified gun exits from {path}", flush=True)
        return events, exits, report

    events, exits, report = solve(*inputs, record=record)
    survivors = exits[events == -1]
    _validate(events, survivors, report, len(phase), len(stops), exit_m, record)
    # Preserve the report's field order so cached and fresh JSON exports agree.
    encoded = json.dumps(report, separators=(",", ":"), allow_nan=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temp:
        staged = Path(temp) / "gun.npz"
        np.savez_compressed(staged, identity=key, events=events, survivors=survivors,
                            report=encoded, checksum=_digest(key, events, survivors, encoded))
        # On Windows rename fails if the target exists. POSIX rename replaces it.
        if os.name == "nt":
            os.rename(staged, path)
        else:
            os.link(staged, path)
    print(f"Saved gun exits to {path}", flush=True)
    return events, exits, report
