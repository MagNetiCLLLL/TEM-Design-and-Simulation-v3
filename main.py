"""Launch the source distribution, including workers spawned by the workbench."""

import os
from pathlib import Path
import sys


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    source = str(root / "src")
    sys.path.insert(0, source)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (source, os.environ.get("PYTHONPATH"))))
    os.environ["TEMSIM_V3_ROOT"] = str(root)
    from temsim.app import run

    raise SystemExit(run())
