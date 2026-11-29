"""Install the simulator and its CAD worker with `python setup.py`."""

import argparse
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import venv


ROOT = Path(__file__).resolve().parent


def environment_python(directory: Path) -> Path:
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not (directory / "pyvenv.cfg").is_file():
        if directory.exists() and any(directory.iterdir()):
            raise RuntimeError(f"Expected a Python virtual environment at {directory}")
        print(f"Creating {directory}", flush=True)
        venv.EnvBuilder(with_pip=True).create(directory)
    if not python.is_file():
        raise RuntimeError(f"Missing Python interpreter in {directory}")
    return python


def nvidia_gpu_present() -> bool:
    smi = shutil.which("nvidia-smi")
    if not smi or sys.platform not in {"win32", "linux"}:
        return False
    try:
        result = subprocess.run(
            [smi, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True, timeout=10, check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0 and bool(result.stdout.strip())


def install() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--gpu", dest="gpu", action="store_true",
                     help="install CUDA 12 packages even if no NVIDIA GPU is detected")
    gpu.add_argument("--cpu-only", dest="gpu", action="store_false",
                     help="omit the optional CUDA packages from this installation")
    parser.set_defaults(gpu=None)
    args = parser.parse_args(sys.argv[2:] if sys.argv[1:2] == ["install"] else sys.argv[1:])
    if sys.implementation.name != "cpython" or struct.calcsize("P") != 8 or not (3, 11) <= sys.version_info[:2] < (3, 14):
        parser.error("Use 64-bit CPython 3.11, 3.12 or 3.13. Python 3.12 is recommended.")
    use_gpu = nvidia_gpu_present() if args.gpu is None else args.gpu
    print(f"Installing the simulator ({'CUDA 12' if use_gpu else 'CPU'}) and STEP CAD.", flush=True)
    runtime = environment_python(ROOT / ".venv")
    cad = environment_python(ROOT / "environment" / "cad")
    for python, requirements in (
        (runtime, ["--editable", ".[gpu]" if use_gpu else "."]),
        (cad, ["--requirement", str(ROOT / "requirements-cad.txt")]),
    ):
        subprocess.run([str(python), "-m", "pip", "install", *requirements], cwd=ROOT, check=True)
        subprocess.run([str(python), "-m", "pip", "check"], cwd=ROOT, check=True)
    print(f"Installation complete. Start the simulator with: \"{runtime}\" \"{ROOT / 'main.py'}\"")
    return 0


if __name__ == "__main__":
    # PEP 517 and PEP 660 invoke setuptools here for metadata, wheels and editable installs.
    if len(sys.argv) > 1 and sys.argv[1] not in {"install", "--gpu", "--cpu-only", "--help", "-h"}:
        from setuptools import setup

        setup()
    else:
        try:
            sys.exit(install())
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            sys.exit(f"Installation failed: {exc}")
