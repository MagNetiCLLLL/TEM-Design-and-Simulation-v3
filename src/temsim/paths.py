"""Project and editable configuration paths."""

from __future__ import annotations

import os
from pathlib import Path
import sys


# Python implementations always live here, even with an external instrument configuration.
PACKAGE_ROOT = Path(__file__).resolve().parent


def project_root() -> Path:
    """Return the root containing editable or wheel-installed configuration."""

    override = os.environ.get("TEMSIM_V3_ROOT")
    if override:
        return Path(override).expanduser().resolve()
    return bundled_root()


def bundled_root() -> Path:
    """Return the application data root, independent of editable instruments."""
    checkout_root = PACKAGE_ROOT.parents[1]
    if (checkout_root / "configs").is_dir():
        return checkout_root
    for prefix in (PACKAGE_ROOT.parent, Path(sys.prefix).resolve()):
        installed_root = prefix / "share" / "tem-design-simulation-v3"
        if (installed_root / "configs").is_dir():
            return installed_root
    return checkout_root


CONFIG_ROOT = project_root() / "configs"
EDS_DETECTOR_CONFIG_ROOT = CONFIG_ROOT / "detectors" / "eds"
EDS_PHYSICS_CONFIG_ROOT = CONFIG_ROOT / "physics" / "eds"
INSTRUMENT_CONFIG_ROOT = CONFIG_ROOT / "instruments"
SPECIMEN_CONFIG_ROOT = CONFIG_ROOT / "specimens"
BUNDLED_SI_CIF = SPECIMEN_CONFIG_ROOT / "Si.cif"
SPECIMEN_SUPPORT_CONFIG_ROOT = CONFIG_ROOT / "specimen_supports"
OPERATING_MODE_CONFIG_ROOT = CONFIG_ROOT / "operating_modes"
