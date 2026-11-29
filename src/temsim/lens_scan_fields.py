"""Reusable, hash-checked nonlinear magnetic fields for Nanoprobe lens-current scans."""

from contextlib import contextmanager
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

import numpy as np

from temsim.branding import application_cache_root
from temsim.joint_fem import current_total_profile, input_file, load_profile
from temsim.paths import project_root


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def lens_currents():
    """Return signed reference currents per physical winding of each meshed round lens."""
    point = load_profile(current_total_profile())
    snapshot = load_profile(input_file(point, "geometry_recipe"))
    result = {}
    for winding, source in snapshot["recipe"]["sources"].items():
        current = snapshot["current_A"][winding]
        if source["kind"] == "round" and current:
            lens = winding.split("/")[0]
            if result.setdefault(lens, current) != current:
                raise ValueError(f"{lens} has unequal baseline winding currents")
    return result


def _request(lens, current):
    currents = lens_currents()
    if (lens not in currents or isinstance(current, bool)
            or not isinstance(current, (int, float)) or not math.isfinite(current)):
        raise ValueError("Select a meshed round lens and a finite signed current (A)")
    point = load_profile(current_total_profile())
    solved = load_profile(current_total_profile().with_name("pole-piece-field.json"))
    scripts = project_root() / "tools/nanoprobe_total_field"
    if solved["initial_solution_sha256"] != point["solution_sha256"]:
        raise ValueError("The reference pole-piece field and working point differ")
    return dict(lens=lens, current_A=float(current), baseline_A=currents[lens],
                reference_solution_sha256=solved["solution_sha256"],
                mesh_sha256=solved["mesh_sha256"], geometry_sha256=solved["geometry_sha256"],
                electrode_request_sha256=point["electrode_request_sha256"],
                input_shas={k: point["assets"][k]["sha256"] for k in
                            ("mesh_recipe", "geometry_recipe", "excitation", "electric_fem")},
                sampling_sha256=_digest(project_root() / "configs/physics/nanoprobe_total_field.toml"),
                programs={name: _digest(scripts / name) for name in
                          ("lens_scan_field.py", "magnetic.py", "magnetic_coordinates.py", "bore.py")})


def _field_key(request):
    return hashlib.sha256(json.dumps(request, sort_keys=True, allow_nan=False).encode()).hexdigest()


def default_scan_cache():
    """Share the checkout's solved points with its GUI, or use the installed user's cache."""
    root = project_root()
    local = root / "tmp" / "lens-scan-fields"
    if (root / "pyproject.toml").is_file() and (root / "src" / "temsim").is_dir():
        try:
            local.mkdir(parents=True, exist_ok=True)
            if os.access(local, os.W_OK):
                return local
        except OSError:
            pass
    return Path(application_cache_root("single-electron-fields"))


@contextmanager
def _solver_slot(root):
    # Each 3-D solve uses tens of GB. Serialize workspace scans and recheck the
    # cache after the OS releases the lock, including after an interrupted scan.
    with (root / ".solver.lock").open("a+b") as lock:
        if os.name == "nt":
            import msvcrt
            if not lock.tell():
                lock.write(b"0")
                lock.flush()
            lock.seek(0)
            while True:
                try:
                    msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
                    break
                except OSError as exc:
                    if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                        raise
                    time.sleep(.25)
        else:
            import fcntl
            fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _publish(work, destination, request):
    """Publish the solver outputs together after checking solution and table identities."""
    solution = load_profile(work / "magnetic2-p2.json")
    tables = load_profile(work / "magnetic2-p2-bore.json")
    sha = _digest(work / "magnetic2-p2.sol")
    if (solution["mesh_sha256"] != request["mesh_sha256"] or sha != solution["solution_sha256"]
            or sha != tables["solution_sha256"] or solution["order"] != 2
            or not 0 <= solution["relative_residual"] < 2e-10 or not solution["iterations"]
            or sha == request["reference_solution_sha256"]):
        raise ValueError("A changed, converged P2 solution is required for this lens-current point")
    for kind in ("gun", "column"):
        if _digest(work / f"magnetic2-p2-{kind}.npz") != tables[f"{kind}_table_sha256"]:
            raise ValueError(f"Invalid native {kind} table")
    excitation = load_profile(work / "excitation.json")["static_currents_A"]
    observed = [value for key, value in excitation.items() if key.split("/")[0] == request["lens"]]
    if not observed or any(value != request["current_A"] for value in observed):
        raise ValueError("The solved winding currents differ from the requested current")
    receipt = dict(**request, key=_field_key(request), solution_sha256=sha, currents_A=excitation,
                   relative_residual=solution["relative_residual"], iterations=len(solution["iterations"]),
                   constitutive_range=solution["constitutive_range"],
                   table_shas={k: tables[f"{k}_table_sha256"] for k in ("gun", "column")})
    completed = work / "completed"
    completed.mkdir()
    for name in ("magnetic2-p2.sol", "magnetic2-p2.json", "magnetic2-p2-bore.json", "magnetic2-p2-gun.npz",
                 "magnetic2-p2-column.npz", "magnetic-input.json", "mesh2.json", "excitation.json"):
        (work / name).replace(completed / name)
    (completed / "field.json").write_text(json.dumps(receipt, indent=2, allow_nan=False), encoding="utf-8")
    completed.rename(destination)


def ensure_scan_field(lens, current_A, cache_root=None):
    """Return a completed point directory; None selects the exact packaged baseline."""
    request = _request(lens, current_A)
    if request["current_A"] == request["baseline_A"]:
        return None
    root = Path(cache_root or default_scan_cache()).resolve()
    root.mkdir(parents=True, exist_ok=True)
    key = _field_key(request)
    destination = root / key

    def cached():
        if not destination.is_dir():
            return False
        receipt = load_profile(destination / "field.json")
        if (receipt.get("key") != key or any(receipt.get(k) != v for k, v in request.items())
                or any(_digest(destination / f"magnetic2-p2-{k}.npz") != receipt["table_shas"][k]
                       for k in ("gun", "column"))):
            raise ValueError(f"The cached field has changed: {destination}")
        return True

    # Published directories are immutable; reading one need not wait for a
    # different working point to finish its nonlinear solve.
    if cached():
        return destination
    with _solver_slot(root):
        if cached():
            return destination
        with TemporaryDirectory(dir=root, prefix=".solving-") as work:
            worker = project_root() / "tools/nanoprobe_total_field/lens_scan_field.py"
            command = [sys.executable, str(worker), work, lens, repr(request["current_A"])]
            opposite = dict(request, current_A=2*request["baseline_A"] - request["current_A"])
            previous = root / _field_key(opposite)
            if (previous / "field.json").is_file():
                command.extend(["--opposite-field", str(previous)])
            subprocess.run(command, check=True)
            _publish(Path(work), destination, request)
    return destination


def load_scan_table(directory, kind):
    """Load the selected native transport grid and verify its current, mesh and magnetic solution."""
    if kind not in ("gun", "column"):
        raise ValueError("Select the gun or column table")
    directory = Path(directory)
    receipt = load_profile(directory / "field.json")
    expected = _request(receipt["lens"], receipt["current_A"])
    if any(receipt.get(k) != v for k, v in expected.items()) or receipt["key"] != _field_key(expected):
        raise ValueError("The solved field does not match the current FEM model and excitation")
    with (directory / f"magnetic2-p2-{kind}.npz").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != receipt["table_shas"][kind]:
            raise ValueError(f"The {kind} field grid differs from the solved field")
        stream.seek(0)
        with np.load(stream, allow_pickle=False) as archive:
            table = {name: archive[name] for name in archive.files}
    if str(table["field_sha"]) != receipt["solution_sha256"]:
        raise ValueError("The force table belongs to another solution")
    return table
