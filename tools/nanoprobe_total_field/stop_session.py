"""Transfer the installed column's absorbing radii from a job to its preview."""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile
from zlib import error as ZlibError

import numpy as np

from temsim.calculation_manifest import solver_source_identity
from temsim.input_io import active_archive
from temsim.paths import project_root


def _key(grid, request):
    """Bind the stops to all physical inputs, before applying a trial foil."""
    digest = sha256()
    digest.update(solver_source_identity().encode())
    digest.update(np.__version__.encode())
    digest.update(np.ascontiguousarray(grid, dtype="<f8").view(np.uint8))
    digest.update(json.dumps(request, sort_keys=True, allow_nan=False).encode())
    root = project_root() / "configs"
    for path in sorted(root.rglob("*.toml")):
        digest.update(path.relative_to(root).as_posix().encode() + b"\0")
        digest.update(sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def installed_radii(grid, request, session, build):
    """Only the read-only display worker may reuse the job's original stop array.

    Population jobs always assemble the full contact geometry themselves.
    No currents, ray paths, particle results or aperture edits are cached.
    """
    if active_archive() is not None:
        return build(grid, request)[0]
    try:
        key = _key(grid, request)
    except (OSError, ValueError, TypeError):
        return build(grid, request)[0]
    path = Path(session.directory) / ("stops-" + key + ".npz")
    if session.read_only:
        try:
            with np.load(path, allow_pickle=False) as data:
                radius = data["radius"]
                if (radius.dtype == np.float64 and radius.shape == (len(grid)-1,)
                        and np.all((radius > 0.) & (radius <= .0028800001))
                        and data["key"].item() == key
                        and sha256(radius).hexdigest() == data["digest"].item()):
                    print("Reusing verified mechanical stops", flush=True)
                    return radius
        except (OSError, ValueError, KeyError, IndexError, TypeError, AttributeError, BadZipFile, EOFError, ZlibError):
            pass
        return build(grid, request)[0]
    radius = build(grid, request)[0]
    try:
        with TemporaryDirectory(dir=path.parent) as temp:
            staged = Path(temp) / "stops.npz"
            np.savez(staged, key=key, radius=radius, digest=sha256(radius).hexdigest())
            staged.replace(path)
    except OSError:
        pass
    return radius
