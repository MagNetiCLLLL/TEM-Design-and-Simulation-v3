"""Method-local gun and deflector drives on shared, installed hardware."""

import math
from numbers import Real

from temsim.component_keys import (
    AC_DEFLECTOR, DESCAN_DEFLECTOR, FEG_DEFLECTOR, FEG_ELECTROSTATIC_LENS,
    THERMIONIC_DEFLECTOR, THERMIONIC_GUN_LENS,
)

_STATIC = (
    "upper_x_mrad", "upper_y_mrad", "lower_x_mrad", "lower_y_mrad",
    "kick_x_mrad", "kick_y_mrad", "alignment_x_mrad", "alignment_y_mrad",
)
_RASTER = (
    "scan_enabled", "scan_amplitude_x_mrad", "scan_amplitude_y_mrad",
    "scan_frame_period_s", "scan_pixels_x", "scan_lines", "scan_pixel_size_nm",
    "upper_coil_gain",
)
_SCAN = {
    AC_DEFLECTOR: _RASTER + (
        "wobble_enabled", "wobble_amplitude_x_mrad", "wobble_amplitude_y_mrad",
        "wobble_period_s", "wobble_phase_deg", "calibration_mode",
        "calibration_record_json", "scan_reference", "pivot_offset_x", "pivot_offset_y",
    ),
    DESCAN_DEFLECTOR: _RASTER + ("descan_target_key", "descan_constraint"),
}
_GUN_FIELDS = ("upper_field_x_mt", "upper_field_y_mt", "lower_field_x_mt", "lower_field_y_mt")
_GUN_DRIVES = {
    FEG_ELECTROSTATIC_LENS: ("voltage_kv",), THERMIONIC_GUN_LENS: ("voltage_kv",),
    FEG_DEFLECTOR: _GUN_FIELDS, THERMIONIC_DEFLECTOR: _GUN_FIELDS,
}


def enable_default_raster(ac, descan):
    """Both new sessions and fresh methods start ready to scan."""
    ac.wobble_enabled = False
    ac.scan_enabled = True
    descan.scan_enabled = True


def validate_steering(rows, *, validate_calibration):
    """Mode shelves may only carry scalar commands, never geometry."""
    if not isinstance(rows, dict):
        raise ValueError("Steering commands must be a table")
    for key, row in rows.items():
        allowed = _GUN_DRIVES.get(key, _STATIC + _SCAN.get(key, ()))
        if not isinstance(row, dict) or set(row).difference(allowed):
            raise ValueError(f"Unexpected steering controls for {key}")
        for name, value in row.items():
            if name in ("scan_enabled", "wobble_enabled"):
                valid = isinstance(value, bool)
            elif name in ("scan_lines", "scan_pixels_x"):
                valid = type(value) is int and value > 0
            elif name in ("calibration_mode", "calibration_record_json", "scan_reference",
                          "descan_target_key", "descan_constraint"):
                valid = isinstance(value, str)
            else:
                valid = isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)
            if not valid:
                raise ValueError(f"Invalid steering command {key}.{name}")
    ac = rows.get(AC_DEFLECTOR, {})
    mode = ac.get("calibration_mode", "automatic")
    if mode not in ("automatic", "held"):
        raise ValueError("Scan calibration mode must be automatic or held")
    if mode == "held":
        validate_calibration(ac.get("calibration_record_json", ""))


def _gun_drives(state):
    """Include the dormant gun family so swapping guns cannot leak a voltage."""
    gun = state.electron_gun
    for part in (getattr(gun, "electrostatic_lens", None), getattr(gun, "deflector", None)):
        if part is not None and part.key in _GUN_DRIVES:
            yield gun.type_key, part.key, vars(part)
    for family, profile in state.electron_gun_profiles.items():
        for key, settings in profile.get("components", {}).items():
            if key in _GUN_DRIVES:
                yield family, key, settings


def exchange_commands(state, incoming, *, ac, descan, gun_factory):
    """Apply the incoming scalar commands and return the previous ones.

    Hardware defaults are supplied by the editor so reading the command
    schema never constructs a column or loads a physics solver.
    """
    outgoing = {}
    enable_default_raster(ac, descan)
    defaults = {ac.key: ac, descan.key: descan}
    for component in (*state.deflectors, *state.corrector_elements, *state.stigmators):
        key = component.key
        names = tuple(name for name in _STATIC if hasattr(component, name)) + _SCAN.get(key, ())
        if not names:
            continue
        outgoing[key] = {name: getattr(component, name) for name in names}
        commands = incoming.get(key, {})
        for name in names:
            default = getattr(defaults.get(key), name, 0.)
            setattr(component, name, commands.get(name, default))
        if key in _SCAN:
            component.reset_drive_calibration()

    for family, key, settings in _gun_drives(state):
        outgoing[key] = {name: settings[name] for name in _GUN_DRIVES[key] if name in settings}
        for name in _GUN_DRIVES[key]:
            value = incoming.get(key, {}).get(name)
            if value is None and name == "voltage_kv":
                value = settings.get("_assembly_default_voltage_kv")
                if value is None:
                    value = gun_factory(family).electrostatic_lens.voltage_kv
            settings[name] = 0. if value is None else value
    return outgoing
