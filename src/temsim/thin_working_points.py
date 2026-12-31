"""Ideal Optics (thin-lens) operating working points.

Thin working points are stored apart from the percent presets in
``configs/operating_modes/catalog.toml`` under ``thin_lens_working_points``.
They set thin-plane equivalent axial fields directly, so they never read the
excitations, presets or results of another calculation method.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import math
import tomllib

from temsim import input_io
from temsim.paths import OPERATING_MODE_CONFIG_ROOT


@dataclass(frozen=True)
class ThinLensSetting:
    field_t: float
    # Optional action plane relative to the specimen upper surface (mm).
    specimen_offset_mm: float | None = None


@dataclass(frozen=True)
class ThinWorkingPoint:
    mode_key: str
    calibration_status: str
    calibration_reference: str
    compatible_columns: tuple[str, ...]
    lenses: dict[str, ThinLensSetting]
    hexapoles_off: tuple[str, ...]
    targets: dict[str, object]


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return float(value)


@input_io.scoped_lru_cache(maxsize=4)
def load_thin_working_points() -> dict[str, ThinWorkingPoint]:
    path = OPERATING_MODE_CONFIG_ROOT / "catalog.toml"
    with input_io.open_input(path) as stream:
        document = tomllib.load(stream)
    rows = document.get("thin_lens_working_points", {})
    if not isinstance(rows, dict):
        raise ValueError(f"{path}: thin_lens_working_points must be a table")
    known = {str(item["key"]) for item in document.get("modes", ())}
    points = {}
    for key, row in rows.items():
        if key not in known:
            raise ValueError(f"{path}: thin working point references an unknown mode {key!r}")
        required = {"calibration_status", "calibration_reference", "compatible_columns", "lenses", "targets"}
        allowed = required | {"hexapoles_off"}
        if not isinstance(row, dict) or set(row) - allowed or not required <= set(row):
            raise ValueError(f"{path}: thin working point {key!r} requires its own controls and qualification record")
        lenses = {}
        for lens, values in row["lenses"].items():
            if not isinstance(values, dict) or set(values) - {"field_t", "specimen_offset_mm"} or "field_t" not in values:
                raise ValueError(f"{path}: thin working point {key!r} lens {lens!r} needs field_t only, plus an optional specimen_offset_mm")
            offset = values.get("specimen_offset_mm")
            lenses[str(lens)] = ThinLensSetting(
                _finite(values["field_t"], f"{key}.{lens}.field_t"),
                None if offset is None else _finite(offset, f"{key}.{lens}.specimen_offset_mm"))
        points[key] = ThinWorkingPoint(
            mode_key=key,
            calibration_status=str(row["calibration_status"]),
            calibration_reference=str(row["calibration_reference"]),
            compatible_columns=tuple(str(v) for v in row["compatible_columns"]),
            lenses=lenses,
            hexapoles_off=tuple(str(v) for v in row.get("hexapoles_off", ())),
            targets=dict(row["targets"]),
        )
    return points


def _installed_column_name(state):
    """Name the installed column when it is one a thin working point can describe."""
    from temsim.operating_modes import has_two_condenser_hardware
    if has_two_condenser_hardware(state):
        return "C2"
    if getattr(state, "image_corrector_installed", False):
        return "C3 + Probe Corrector + B-COR"
    if getattr(state, "probe_corrector_installed", False):
        return "C3 + Probe Corrector"
    return None


def apply_thin_working_point(state, mode_key: str, *, column_name: str | None = None) -> ThinWorkingPoint | None:
    """Write one stored thin working point into the live thin planes.

    Returns the applied point, or None when the mode/column has none. Fails
    without changing the state when a referenced lens or station is missing.
    """
    from temsim.editable_auxiliary import _STATIONS
    from temsim.editable_optics import _reset_caches, set_thin_lens
    from temsim.operating_modes import validate_illumination_devices

    if state.simulation_mode != "ideal_thin":
        raise ValueError("Thin working points apply only in Ideal Optics (thin-lens) mode")
    point = load_thin_working_points().get(mode_key)
    column = column_name if column_name is not None else _installed_column_name(state)
    if point is None or column not in point.compatible_columns:
        return None
    validate_illumination_devices((*point.lenses, *point.hexapoles_off))
    lens_keys = {lens.key for lens in state.lenses}
    missing = set(point.lenses) - lens_keys
    stations = state.thin_lens_planes.get(_STATIONS, {})
    hexapole_rows = {k: row for k, row in stations.items() if row.get("owner") in point.hexapoles_off}
    missing |= set(point.hexapoles_off) - {row["owner"] for row in hexapole_rows.values()}
    if missing:
        raise ValueError(f"Thin working point {mode_key!r} references missing elements: {', '.join(sorted(missing))}")
    if any(row.get("order") != 3 for row in hexapole_rows.values()):
        raise ValueError(f"Thin working point {mode_key!r}: hexapoles_off must name hexapole stations")
    saved = deepcopy(state.thin_lens_planes)
    try:
        surface = float(state.sample.upper_surface_z_mm)
        for lens, setting in point.lenses.items():
            z = None if setting.specimen_offset_mm is None else surface + setting.specimen_offset_mm
            set_thin_lens(state, lens, field_t=setting.field_t, z_mm=z)
        for row in hexapole_rows.values():
            row["x"] = row["y"] = 0.
    except Exception:
        state.thin_lens_planes = saved
        _reset_caches(state)
        raise
    _reset_caches(state)
    return point


def apply_current_thin_working_point(state) -> ThinWorkingPoint | None:
    """Apply the working point of the live illumination mode, if one is stored."""
    from temsim.operating_modes import condenser_mode_key
    key = condenser_mode_key(state)
    return apply_thin_working_point(state, key) if key else None
