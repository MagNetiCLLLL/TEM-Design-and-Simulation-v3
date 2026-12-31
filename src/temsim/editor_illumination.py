"""Private, signed illumination controls for the two editable column models."""

from copy import deepcopy
import math
import tomllib

from temsim import input_io
from temsim.paths import OPERATING_MODE_CONFIG_ROOT


COLUMN = "C3 + Probe Corrector"
FILES = {"ideal_thin": "thin_illumination.toml", "ideal_coil": "coil_illumination.toml"}
MODES = ("nano_probe", "micro_probe")
DRIVES = ("condenser_lens_1", "condenser_lens_2", "condenser_lens_3", "adapter_lens",
          "probe_tl22_lens", "probe_tl21_lens", "probe_tl12_lens", "mini_condenser")


def _validated(values):
    if not isinstance(values, dict) or set(values) - set(DRIVES):
        raise ValueError("An editor illumination can set only its eight incident round lenses")
    for key, value in values.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} requires a finite signed drive")
    return dict(values)


@input_io.scoped_lru_cache(maxsize=4)
def working_points(method):
    path = OPERATING_MODE_CONFIG_ROOT / FILES[method]
    if input_io.active_archive() is not None and not input_io.is_file(path):
        # Earlier portable instruments own their saved drives.
        return {}
    with input_io.open_input(path) as stream:
        settings = tomllib.load(stream)
    if set(settings) != set(MODES):
        raise ValueError(f"{path} needs independent nano_probe and micro_probe working points")
    result = {mode: _validated(settings[mode]) for mode in MODES}
    if any(set(row) != set(DRIVES) for row in result.values()):
        raise ValueError(f"{path} needs all eight illumination controls per working point")
    return result


def validated_edits(profiles):
    """Retain only non-default incident strengths in the inactive mode."""
    if not isinstance(profiles, dict) or set(profiles) - set(FILES):
        raise ValueError("Unknown illumination method")
    for method, rows in profiles.items():
        if not isinstance(rows, dict) or set(rows) - set(MODES):
            raise ValueError(f"Unknown illumination setting for {method}")
        for values in rows.values():
            _validated(values)
    return deepcopy(profiles)


def installed(state, column_name):
    from temsim.thin_working_points import _installed_column_name
    return (column_name == COLUMN and _installed_column_name(state) == COLUMN
            and set(DRIVES) <= {lens.key for lens in state.lenses})


def apply_drives(state, method, old, new, *, reset=False):
    """Switch one editor's incident drives, preserving manual tuning per probe.

    A combined working-point reset discards overrides of the requested
    illumination only. The outside operating-mode transaction rolls back
    both banks and all active values if a downstream check fails.
    """
    from temsim.editable_optics import set_thin_lens, set_coil_current

    points = working_points(method)
    if not points:
        return ()
    coil = method == "ideal_coil"
    live = state.ideal_coil_inputs if coil else state.thin_lens_planes
    field = "current_a" if coil else "field_t"
    profiles = validated_edits(getattr(state, "editor_illumination_edits", {}))
    edits = profiles.setdefault(method, {})
    if old != new and old in points:
        previous = {key: live[key][field] for key in DRIVES
                    if field in live.get(key, {}) and live[key][field] != points[old][key]}
        if previous:
            edits[old] = _validated(previous)
        else:
            edits.pop(old, None)
    overrides = edits.pop(new, {})
    if reset:
        overrides = {}
    if not edits:
        profiles.pop(method)
    if profiles:
        state.editor_illumination_edits = profiles
    else:
        vars(state).pop("editor_illumination_edits", None)
    # Thin pair initialization writes these drives together with the fixed
    # objective sheet. Only swap its inactive edits here, before that write.
    if new not in points or (reset and not coil):
        return ()

    if coil and any("pack_currents_a" in live.get(key, {}) for key in DRIVES):
        raise ValueError("Series-current illumination cannot replace independent pack currents")
    for key in DRIVES:
        target = overrides.get(key, points[new][key])
        if coil:
            set_coil_current(state, key, target)
            if key not in overrides:
                live[key]["current_source"] = "Ideal coil illumination"
        else:
            set_thin_lens(state, key, field_t=target)
    return DRIVES
