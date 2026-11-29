"""Locate the resources shipped with this standalone FEM worker."""

import sys
from pathlib import Path

source_tree = Path(__file__).resolve().parents[2] / "src"
if (source_tree / "temsim" / "__init__.py").is_file():
    sys.path.insert(0, str(source_tree))

from temsim.paths import project_root

ROOT = project_root()
