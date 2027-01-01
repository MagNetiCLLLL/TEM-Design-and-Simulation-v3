"""Series-current operating points for the editable C3 air-core projector."""

from copy import copy
import math
import tomllib

from temsim import input_io
from temsim.paths import OPERATING_MODE_CONFIG_ROOT

OBJECTIVE = "objective_lens"
PROJECTORS = ("diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")
MODES = ("imaging", "diffraction")
FILE = "coil_projection.toml"


def _currents(row, keys):
    if not isinstance(row, dict) or set(row) - set(keys):
        raise ValueError("Invalid lens in Ideal Coil projection settings")
    for key, value in row.items():
        if type(value) not in (int, float) or not math.isfinite(value):
            raise ValueError(f"{key} needs a finite signed current in amperes")
    return dict(row)


@input_io.scoped_lru_cache(maxsize=1)
def working_points():
    """The objective is common to both modes and both physical winding packs."""
    path = OPERATING_MODE_CONFIG_ROOT / FILE
    if input_io.active_archive() is not None and not input_io.is_file(path):
        return {}  # Portable instruments predating this file own their currents.
    with input_io.open_input(path) as stream:
        points = tomllib.load(stream)
    if set(points) != {"objective", *MODES}:
        raise ValueError(f"{path} needs one shared objective and two independent relays")
    for name, row in points.items():
        keys = (OBJECTIVE,) if name == "objective" else PROJECTORS
        if len(_currents(row, keys)) != len(keys):
            raise ValueError(f"Incomplete {name} series currents in {path}")
    return points


@input_io.scoped_lru_cache(maxsize=2)
def section_ratios():
    """Read optional electrical defaults in the active instrument's input scope."""
    path = OPERATING_MODE_CONFIG_ROOT / "coil_sections.toml"
    if not input_io.is_file(path):
        return {}  # Unsegmented installations and earlier portable instruments.
    with input_io.open_input(path) as stream:
        tables = tomllib.load(stream)
    if not tables:
        return {}
    if set(tables) != {"objective", "projectors"}:
        raise ValueError(f"{path} needs shared objective and projector sections")
    result = {}
    for name, keys in (("objective", (OBJECTIVE,)), ("projectors", PROJECTORS)):
        group = tables[name]
        if not isinstance(group, dict) or set(group) != set(keys):
            raise ValueError(f"Unexpected or missing {name} winding in {path}")
        for key, values in group.items():
            if not isinstance(values, list) or any(
                    type(v) not in (int, float) or not math.isfinite(v) for v in values):
                raise ValueError(f"{key} needs an array of finite signed current ratios")
            if values:
                result[key] = tuple(values)
    return result


def _initialize_sections(state, key, ratios):
    """Mirror OL ratios from the specimen outward. Projectors run in increasing Z."""
    from temsim.coil_winding import INTERVAL_TURNS_FIELD
    from temsim.ideal_coil_segments import axial_recipe, set_current_segments

    winding, = (part for part in state._resolved_assembly.parts
                if part.data.get("mechanical_profile") == "magnetic_excitation_coil"
                and part.data.get("field_source_key") == key)
    counts = tuple(winding.data.get(INTERVAL_TURNS_FIELD, (winding.data["winding_turn_count"],)))
    if len(counts) != (2 if key == OBJECTIVE else 1) or len(set(counts)) != 1:
        raise ValueError(f"{key} has incompatible winding intervals")
    if any(turns % len(ratios) for turns in counts):
        raise ValueError(f"{key} needs an integer turn count in each equal-width section")
    currents = (*reversed(ratios), *ratios) if key == OBJECTIVE else ratios
    recipe = axial_recipe(winding.key, counts, len(ratios), current_ratios=currents)
    set_current_segments(state, key, recipe)


def validated_edits(profiles):
    if not isinstance(profiles, dict) or set(profiles) - set(MODES):
        raise ValueError("Unknown Ideal Coil projection")
    return {mode: _currents(row, PROJECTORS) for mode, row in profiles.items()}


def apply_relay(state, new, previous_mode, *, initialize=False):
    """Swap DL, IL, P1 and P2 atomically, retaining edits per projection.

    Only initial instrument setup can populate a missing objective drive.
    Exciting the series winding once updates its physical field on both sides.
    """
    from temsim.editable_optics import _reset_caches, set_coil_current
    from temsim.ideal_coil_segments import FIELD

    points = working_points()
    old = "imaging" if previous_mode == "image" else "diffraction"
    live = state.ideal_coil_inputs
    if any("pack_currents_a" in live.get(key, {}) for key in PROJECTORS):
        raise ValueError("Series-current projection cannot replace independent pack currents")
    edits = validated_edits(getattr(state, "coil_projection_edits", {}))
    if old != new or initialize:
        manual = {key: live[key]["current_a"] for key in PROJECTORS
                  if "current_a" in live.get(key, {}) and live[key]["current_a"] != points[old][key]}
        if manual:
            edits[old] = _currents(manual, PROJECTORS)
        else:
            edits.pop(old, None)
    overrides = edits.pop(new, {})
    drives = dict(points[new])
    if initialize and not {"current_a", "pack_currents_a"}.intersection(live.get(OBJECTIVE, {})):
        drives.update(points["objective"])

    # Each set validates a new row against the installed winding geometry.
    # Publish only after all the assignments succeed.
    trial = copy(state)
    trial.ideal_coil_inputs = dict(live)
    for key, default in drives.items():
        # The electrical grouping belongs to the lens, not to either relay.
        # Populate only a pristine drive. Subsequent switches update its
        # scalar current and preserve custom recipes, including a manual reset.
        if (not live.get(key) and FIELD not in trial.lens_field_map_descriptors.get(key, {})
                and (ratios := section_ratios().get(key))):
            _initialize_sections(trial, key, ratios)
        set_coil_current(trial, key, overrides.get(key, default))
        if key not in overrides:
            trial.ideal_coil_inputs[key]["current_source"] = (
                "Ideal coil shared objective" if key == OBJECTIVE else f"Ideal coil {new}")
    state.ideal_coil_inputs = trial.ideal_coil_inputs
    state.lens_field_map_descriptors = trial.lens_field_map_descriptors
    state.projector_mode = "image" if new == "imaging" else "diffraction"
    if edits:
        state.coil_projection_edits = edits
    else:
        vars(state).pop("coil_projection_edits", None)
    _reset_caches(state)
    return tuple(drives)
