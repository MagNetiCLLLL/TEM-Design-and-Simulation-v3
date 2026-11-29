"""Cancellable native tessellation of one winding assembly for a GUI worker."""

from concurrent.futures import CancelledError
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import traceback

from temsim.physics.wave_process_packets import read_packet, read_worker_result, write_packet


def build_winding_meshes(solids, angular_segments, stop):
    if stop.is_set():
        raise CancelledError()
    with TemporaryDirectory(prefix="temsim-winding-") as directory:
        root = Path(directory)
        request, size = write_packet(root / "input", (solids, angular_segments))
        output = root / "output"
        if stop.is_set():
            raise CancelledError()
        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(dict.fromkeys(
            os.path.abspath(entry or os.curdir) for entry in sys.path if isinstance(entry, str)))
        executable = sys.executable
        if os.name == "nt" and sys.prefix != sys.base_prefix:
            # Directly own the interpreter rather than the Windows venv launcher.
            executable = sys._base_executable
            env["__PYVENV_LAUNCHER__"] = sys.executable
        with (root / "worker.log").open("w+b") as log:
            process = subprocess.Popen(
                [executable, "-m", "temsim.cad_mesh_worker", request, str(size), str(output)],
                stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, env=env,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            try:
                while process.poll() is None:
                    if stop.wait(.05):
                        raise CancelledError()
                if stop.is_set():
                    raise CancelledError()
                if process.returncode:
                    log.seek(max(0, log.seek(0, os.SEEK_END) - 4096))
                    diagnostic = log.read().decode(errors="replace").strip()
                    raise RuntimeError(f"Winding mesh worker exited with code {process.returncode}. {diagnostic}")
                return read_worker_result((output, output.stat().st_size))
            finally:
                if process.poll() is None:
                    process.kill()
                    process.wait()


def _run(request, size, output):
    from temsim.cad_mesh import meshes_from_solids

    try:
        solids, segments = read_packet((request, int(size)))
        result = (True, meshes_from_solids(solids, segments), None)
    except Exception as exc:
        result = (False, exc, traceback.format_exc())
    write_packet(output, result)


if __name__ == "__main__":
    _run(*sys.argv[1:])
