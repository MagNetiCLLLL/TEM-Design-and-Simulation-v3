"""Application identity and per-release storage locations."""

from __future__ import annotations

import os
from pathlib import Path


APP_NAME = "TEM Design & Simulation 3"
APP_SUBTITLE = "An Interactive TEM/STEM Platform for Education and Research"
WINDOW_TITLE = f"{APP_NAME} — {APP_SUBTITLE}"
ORGANIZATION_NAME = APP_NAME
DISTRIBUTION_NAME = "tem-design-simulation"
RECORDER_NAME = f"{APP_NAME} Instrument Recorder"


def application_settings():
    """Keep this release's editor settings independent of other versions."""
    from PySide6.QtCore import QSettings

    return QSettings(ORGANIZATION_NAME, APP_NAME)


def recorder_settings():
    """Keep recorder output paths and geometry separate from workbench settings."""
    from PySide6.QtCore import QSettings

    return QSettings(ORGANIZATION_NAME, RECORDER_NAME)


def _application_storage_base() -> Path:
    local = str(os.environ.get("LOCALAPPDATA", "")).strip()
    return Path(local) if local else Path.home() / ".cache"


def application_cache_root(directory: str, *, reuse_legacy: bool = False) -> Path:
    """Return the v3 cache location, including for callers using the old signature."""
    return _application_storage_base() / APP_NAME / directory


def application_result_library_root() -> Path:
    """Return the persistent v3 result library."""
    return _application_storage_base() / APP_NAME / "saved_results"
