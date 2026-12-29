"""Install the simulator and its CAD worker with `python setup.py`."""

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
import venv


ROOT = Path(__file__).resolve().parent
CAD_PACKAGES = ("cadquery==2.6.1", "numpy==2.2.6")


def environment_python(directory: Path) -> Path:
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    configured = (directory / "pyvenv.cfg").is_file()
    if not configured or not python.is_file():
        if not configured and directory.exists() and any(directory.iterdir()):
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


def repair_split_qt(python: Path, check_output: str) -> bool:
    """Repair obsolete split wheels that overlap the project's Qt distribution."""
    conflicts = set(re.findall(
        r"^(pyside6-pdf|pyside6-webengine) \S+ has requirement pyside6-(?:essentials|addons)==",
        check_output.lower().replace("_", "-"), re.MULTILINE,
    ))
    if not conflicts:
        return False

    pip = [str(python), "-m", "pip"]
    listing = subprocess.check_output([*pip, "list", "--local", "--not-required", "--format=json"], text=True)
    removable = {row["name"].lower().replace("_", "-") for row in json.loads(listing)}
    if not conflicts <= removable:
        print("Another installed package depends on a conflicting Qt extension.", file=sys.stderr)
        return False

    version = subprocess.check_output(
        [str(python), "-c", "from importlib.metadata import version; print(version('PySide6'))"],
        text=True,
    ).strip()
    qt = f"PySide6=={version}"
    print(f"Repairing {qt} and removing conflicting extensions: {', '.join(sorted(conflicts))}", flush=True)
    with TemporaryDirectory(prefix="temsim-qt-") as wheels:
        # Stage the complete replacement before uninstalling shared DLLs and Python modules.
        subprocess.run([*pip, "download", "--only-binary=:all:", "--dest", wheels, qt], check=True)
        subprocess.run([*pip, "uninstall", "-y", "PySide6", "PySide6-Addons", "PySide6-Essentials",
                        *sorted(conflicts)], check=True)
        subprocess.run([*pip, "install", "--no-index", "--find-links", wheels, qt], check=True)
    return True


def install_packages(python: Path, *requirements: str, repair_qt: bool = False) -> None:
    pip = [str(python), "-m", "pip"]
    subprocess.run([*pip, "install", *requirements], cwd=ROOT, check=True)
    check = [*pip, "check"]
    result = subprocess.run(check, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    print(result.stdout, end="", flush=True)
    if result.returncode and repair_qt and repair_split_qt(python, result.stdout):
        subprocess.run(check, cwd=ROOT, check=True)
    else:
        result.check_returncode()


def install() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    gpu = parser.add_mutually_exclusive_group()
    gpu.add_argument("--gpu", "--all", dest="gpu", action="store_true",
                     help="install CUDA 12 packages even if no NVIDIA GPU is detected")
    gpu.add_argument("--cpu-only", dest="gpu", action="store_false",
                     help="omit the optional CUDA packages from this installation")
    gpu.add_argument("--cad-only", action="store_true", help="install or repair only the separate STEP CAD environment")
    parser.add_argument("--cad", action="store_true", help="include STEP CAD (already included by default)")
    preview = parser.add_mutually_exclusive_group()
    preview.add_argument("--prepare-preview", dest="preview", action="store_true",
                         help="calculate the first local Thin Lens preview now, also on an existing installation")
    preview.add_argument("--skip-preview", dest="preview", action="store_false",
                         help="defer first-launch particle transport until the GUI is opened")
    parser.set_defaults(preview=None)
    parser.set_defaults(gpu=None)
    args = parser.parse_args(sys.argv[2:] if sys.argv[1:2] == ["install"] else sys.argv[1:])
    supported_python = (3, 11) <= sys.version_info[:2] < (3, 14)
    if sys.implementation.name != "cpython" or struct.calcsize("P") != 8 or not supported_python:
        parser.error("Use 64-bit CPython 3.11, 3.12 or 3.13. Python 3.12 is recommended.")
    if not args.cad_only:
        if not (ROOT / "pyproject.toml").is_file():
            parser.error("Run setup.py from the source checkout for a full installation, or use --cad-only here.")
        use_gpu = nvidia_gpu_present() if args.gpu is None else args.gpu
        print(f"Installing the simulator ({'CUDA 12' if use_gpu else 'CPU'}) and STEP CAD.", flush=True)
        new_install = not (ROOT / ".venv" / "pyvenv.cfg").is_file()
        runtime = environment_python(ROOT / ".venv")
        install_packages(runtime, "--editable", ".[gpu]" if use_gpu else ".", repair_qt=True)
    cad = environment_python(ROOT / "environment" / "cad")
    install_packages(cad, *CAD_PACKAGES)
    print(f"STEP CAD environment ready: {cad}", flush=True)
    if not args.cad_only:
        if args.preview or (new_install and args.preview is None):
            print("Preparing the first Thin Lens preview locally. This one-time calculation may take several minutes.", flush=True)
            result = subprocess.run([str(runtime), "-m", "temsim.gui.prepare_preview"], cwd=ROOT)
            if result.returncode:
                print("Preview unavailable. The GUI will calculate on first use.", file=sys.stderr, flush=True)
        print(f"Installation complete. Start the simulator with: \"{runtime}\" \"{ROOT / 'main.py'}\"")
    return 0


if __name__ == "__main__":
    # PEP 517 and PEP 660 invoke setuptools here for metadata, wheels and editable installs.
    install_args = {"install", "--gpu", "--cpu-only", "--all", "--cad", "--cad-only",
                    "--skip-preview", "--prepare-preview", "--help", "-h"}
    if len(sys.argv) > 1 and sys.argv[1] not in install_args:
        from setuptools import setup

        setup()
    else:
        try:
            sys.exit(install())
        except (OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            sys.exit(f"Installation failed: {exc}")
