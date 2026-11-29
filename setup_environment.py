"""Set up this checkout with Python 3.11–3.13. Run with --help for options."""

import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def environment_python(directory: Path) -> Path:
    python = directory / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if not (directory / "pyvenv.cfg").is_file() or not python.is_file():
        print(f"Creating virtual environment at {directory}", flush=True)
        subprocess.run([sys.executable, "-m", "venv", str(directory)], check=True)
    return python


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


def install(python: Path, *requirements: str, repair_qt: bool = False) -> None:
    print(f"Installing with {python}", flush=True)
    subprocess.run([str(python), "-m", "pip", "install", *requirements], cwd=ROOT, check=True)
    check = [str(python), "-m", "pip", "check"]
    result = subprocess.run(check, cwd=ROOT, stdout=subprocess.PIPE, text=True)
    print(result.stdout, end="", flush=True)
    if result.returncode and repair_qt and repair_split_qt(python, result.stdout):
        subprocess.run(check, cwd=ROOT, check=True)
    else:
        result.check_returncode()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Install this project and its dependencies in the project's .venv.",
        epilog="The optional live microscope recorder also needs licensed AutoScript TEM 1.18.0 vendor wheels.",
    )
    parser.add_argument("--gpu", action="store_true", help="Include the CUDA 12 Python packages.")
    parser.add_argument("--cad", action="store_true", help="Install STEP tools separately in environment/cad.")
    parser.add_argument("--all", action="store_true", help="Include both GPU and CAD packages.")
    args = parser.parse_args()
    if not (3, 11) <= sys.version_info[:2] < (3, 14):
        parser.exit(1, "Run this script with Python 3.11, 3.12 or 3.13.\n")

    try:
        python = environment_python(ROOT / ".venv")
        install(python, "--editable", ".[gpu]" if args.gpu or args.all else ".", repair_qt=True)
        if args.cad or args.all:
            cad_python = environment_python(ROOT / "environment" / "cad")
            install(cad_python, "--requirement", "requirements-cad.txt")
    except subprocess.CalledProcessError as exc:
        print(f"Setup failed (exit code {exc.returncode}). See the command output above.", file=sys.stderr)
        return exc.returncode
    except OSError as exc:
        print(f"Setup failed: {exc}", file=sys.stderr)
        return 1

    print(f"Setup complete. Simulator interpreter: {python}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
