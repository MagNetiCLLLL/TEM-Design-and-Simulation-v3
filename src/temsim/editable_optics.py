"""Plane strengths and prescribed winding currents for the two editable models."""

from copy import copy
import json
import math
import tomllib
from numbers import Integral, Real

from temsim.component_keys import CONDENSER_LENS_KEYS
from temsim import input_io
from temsim.paths import OPERATING_MODE_CONFIG_ROOT


def _finite(value, name):
    if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
        raise ValueError(f"{name} must be finite")
    return float(value)


def _lens(state, key):
    lens = next((lens for lens in state.lenses if lens.key == key), None)
    if lens is None:
        raise ValueError(f"No round lens named {key}")
    native = state.condenser_system[key] if key in CONDENSER_LENS_KEYS else lens
    return lens, native


def _reset_caches(state):
    for name in ("_runtime_lens_field_provider_cache", "_runtime_copper_coil_provider_cache",
                 "_unified_field_runtime_cache", "_effective_aberration_cache", "_multiplane_transfer_cache"):
        vars(state).pop(name, None)


@input_io.scoped_lru_cache(maxsize=4)
def _initial_thin_fields():
    path = OPERATING_MODE_CONFIG_ROOT / "thin_defaults.toml"
    if input_io.active_archive() is not None and not input_io.is_file(path):
        # Older snapshots carry their own planes. Any missing plane starts off.
        return {}
    with input_io.open_input(path) as stream:
        return {k: _finite(v, k) for k, v in tomllib.load(stream)["field_t"].items()}


def _initial_plane(lens, native):
    from temsim.physics.lens_field_provider import _analytic_gaussian_terms, _runtime_lens_state
    from temsim.physics.thin_optics import gaussian_integrals

    # Use only the installed unit profile to determine the two optical
    # moments. The signed excitation belongs to the thin model.
    source = copy(_runtime_lens_state(native))
    strength = float(source.b0_t)
    if hasattr(source, "upper_b0_t"):
        strength = max(float(source.upper_b0_t), float(source.lower_b0_t))
        if strength == 0:
            source.upper_b0_t = source.lower_b0_t = 1.
    elif strength == 0:
        source.b0_t = 1.
    scale = strength or 1.
    field = _initial_thin_fields().get(lens.key, 0.)
    source.percent, source.enabled, source.polarity = 100., True, 1
    first, square = gaussian_integrals(_analytic_gaussian_terms(source))
    return dict(z_mm=float(lens.z_mm), field_t=field, first_moment_mm=first*1000/scale,
                second_moment_mm=square*1000/scale**2)


def _plane(state, lens, native):
    row = getattr(state, "thin_lens_planes", {}).get(lens.key)
    if row is None:
        row = _initial_plane(lens, native)
    z = _finite(row["z_mm"], "Thin plane z (mm)")
    b = _finite(row["field_t"], "Equivalent axial field (T)")
    first = _finite(row["first_moment_mm"], "First field calibration (mm)")
    second = _finite(row["second_moment_mm"], "Second field calibration (mm)")
    if z < 0 or second <= 0:
        raise ValueError("Thin plane z must be nonnegative and its second field calibration positive")
    return dict(z_mm=z, field_t=b, first_moment_mm=first, second_moment_mm=second,
                field_integral_t_mm=_finite(b*first, "Integrated axial field"),
                focus_integral_t2_mm=_finite(b*b*second, "Integrated squared axial field"))


def discard_imported_fem_currents(state):
    """Migrate old editor inputs while preserving explicitly set coil currents and geometry."""
    saved = state.ideal_coil_inputs
    saved.pop("_fem_excitation", None)
    for row in saved.values():
        if isinstance(row, dict) and row.get("current_source") in (
            "FEM winding", "No matching FEM winding (0 A)",
        ):
            for key in ("current_a", "pack_currents_a", "current_source"):
                row.pop(key, None)


def _switch_steering(state, previous):
    """Leave the first method's preselection edits live. Restore private commands on later switches."""
    target = state.simulation_mode
    if previous == target:
        return
    profiles = state.simulation_mode_profiles
    saved = profiles.get(target, {}).get("steering")
    if previous is None and saved is None:
        return

    from temsim.editable_steering import exchange_commands
    from temsim.optics.ac_deflector import create_ac_deflector
    from temsim.optics.descan_deflector import create_descan_deflector
    from temsim.optics.electron_gun import create_electron_gun
    from temsim.physics.scan_calibration import held, restore_held

    outgoing = exchange_commands(state, saved or {}, ac=create_ac_deflector(),
                                 descan=create_descan_deflector(), gun_factory=create_electron_gun)
    if previous is not None:
        profiles[previous]["steering"] = outgoing
    if saved is not None:
        del profiles[target]["steering"]
    if held(state):
        restore_held(state)


def select_optics_mode(state, mode):
    """Enter the normal thin-plane or vacuum-coil executor and keep private edits."""
    from temsim.simulation_modes import switch_mode
    from temsim.round_lens_models import set_gaussian_geometry_coupling, set_round_lens_field_model

    if mode not in ("thin", "coil"):
        raise ValueError("Expected 'thin' or 'coil'")
    previous = state.simulation_mode if (
        state.simulation_mode == "ideal_thin" or
        (state.simulation_mode == "unified" and state.round_lens_field_model == "copper_coil")
    ) else None
    target = "ideal_thin" if mode == "thin" else "unified"
    controls = model_defaults = None
    if previous is not None and previous != target:
        from temsim.editable_controls import exchange_controls
        controls, model_defaults = exchange_controls(state, target)
    if mode == "thin":
        # Resolve these before switching, including currently disabled lenses.
        defaults = {lens.key: _initial_plane(lens, _lens(state, lens.key)[1]) for lens in state.lenses
                    if lens.key not in state.thin_lens_planes}
        first_entry = not any(lens.key in state.thin_lens_planes for lens in state.lenses)
        if state.simulation_mode == "unified":
            set_gaussian_geometry_coupling(state, "fixed_calibration")
            set_round_lens_field_model(state, "gaussian")
        switch_mode(state, "ideal_thin", model_defaults=model_defaults)
        _switch_steering(state, previous)
        state.thin_lens_planes.update(defaults)
        from temsim.editable_auxiliary import initialize_thin_stations
        initialize_thin_stations(state)
        if first_entry:
            # A stored thin working point takes precedence over standby values.
            from temsim.thin_working_points import apply_current_thin_working_point
            apply_current_thin_working_point(state)
    else:
        switch_mode(state, "unified", model_defaults=model_defaults)
        set_gaussian_geometry_coupling(state, "fixed_calibration")
        set_round_lens_field_model(state, "copper_coil")
        _switch_steering(state, previous)
        discard_imported_fem_currents(state)
    if controls is not None:
        state.simulation_mode_profiles[previous]["optical_controls"] = controls
        state.simulation_mode_profiles.get(target, {}).pop("optical_controls", None)
    _reset_caches(state)


def set_thin_lens(state, key, *, field_t=None, z_mm=None):
    """Edit a signed equivalent field in tesla and its single action plane."""
    if state.simulation_mode != "ideal_thin":
        raise ValueError("Direct optical field inputs require Thin Lens mode")
    row = _plane(state, *_lens(state, key))
    if z_mm is not None:
        row["z_mm"] = _finite(z_mm, "Thin plane z (mm)")
        if row["z_mm"] < 0:
            raise ValueError("Thin plane z must be nonnegative")
    if field_t is not None:
        row["field_t"] = _finite(field_t, "Equivalent axial field (T)")
    _finite(row["field_t"] * row["first_moment_mm"], "Integrated axial field")
    _finite(row["field_t"] * row["field_t"] * row["second_moment_mm"], "Thin focusing integral")
    state.thin_lens_planes[key] = {k:row[k] for k in ("field_t","z_mm","first_moment_mm","second_moment_mm")}
    _reset_caches(state)


def _coil_mode(state):
    if state.simulation_mode != "unified" or state.round_lens_field_model != "copper_coil":
        raise ValueError("Winding inputs require Ideal Coil mode")


def _winding_data(parts, key):
    return [p for p in parts if p["data"].get("mechanical_profile") == "magnetic_excitation_coil"
            and p["data"].get("field_source_key") == key]


def _winding_controls(part):
    d = part["data"]
    intervals = d.get("material_intervals_mm", ((part["start_z_mm"], part["end_z_mm"]),))
    return dict(key=part["key"], turns=int(d["winding_turn_count"]),
                inner_diameter_mm=d["mechanical_inner_diameter_mm"],
                outer_diameter_mm=d["mechanical_outer_diameter_mm"],
                axial_intervals_mm=[list(pair) for pair in intervals],
                interval_turn_counts=list(d.get("winding_interval_turn_counts", ())))


def apply_winding_edits(state, key, windings):
    saved = getattr(state, "ideal_coil_inputs", {}).get(key, {})
    by_key = {w["key"]: w for w in windings}
    for name, row in saved.get("windings", {}).items():
        if name not in by_key:
            raise ValueError(f"{key}: winding {name} is absent from the installed assembly")
        part = by_key[name]
        turns, inner, outer, intervals = _validated_winding(**{k:row[k] for k in
            ("turns","inner_diameter_mm","outer_diameter_mm","axial_intervals_mm")})
        d = part["data"]
        d.update(winding_turn_count=turns, mechanical_inner_diameter_mm=inner,
                 mechanical_outer_diameter_mm=outer, material_intervals_mm=intervals)
        if row.get("interval_turn_counts"):
            d["winding_interval_turn_counts"] = list(row["interval_turn_counts"])
        else:
            d.pop("winding_interval_turn_counts", None)
    return saved


def _coil_geometry(state, key):
    from temsim.physics.lens_field_provider import lens_geometry_binding
    lens, native = _lens(state, key)
    binding = lens_geometry_binding(state, key, native, map_compatibility=False)
    parts = json.loads(binding.canonical_geometry_json)["lens_assembly"]["parts"]
    windings = _winding_data(parts, key)
    if not windings:
        raise ValueError(f"{key} has no installed winding")
    apply_winding_edits(state, key, windings)
    return lens, native, binding, windings


def lens_controls(state, lens_key):
    if state.simulation_mode == "ideal_thin":
        return _plane(state, *_lens(state, lens_key))
    _coil_mode(state)
    from temsim.lens_pose import lens_pose_registration
    from temsim.physics.copper_coil_field_provider import resolve_copper_coil_provider
    lens, native, binding, windings = _coil_geometry(state, lens_key)
    provider = resolve_copper_coil_provider(state, lens_key, native, binding, lens_pose_registration(state, lens_key))
    rows = [_winding_controls(part) for part in windings]
    count = sum(row["turns"] for row in rows)
    ampere_turns = math.fsum(c.ampere_turns for c in provider.potential.coils)
    edits = state.ideal_coil_inputs.get(lens_key, {})
    # A reverse group changes total NI without changing the series drive.
    operating = provider.potential.provenance.get("winding_current_definition", {})
    current = edits.get("current_a", operating.get("current_a", ampere_turns / count))
    source = edits.get("current_source", "Installed winding")
    if edits.get("pack_currents_a"):
        source += " (axial pack currents in A: "+", ".join(map(str,edits["pack_currents_a"]))+")"
    return dict(z_mm=float(lens.z_mm), field_t=float(provider.magnetic_field_t(lens.z_mm)),
                current_a=current, turns=count, ampere_turns=ampere_turns, windings=rows, current_source=source)


def _commit_coil_input(state, key, row):
    # Validate the combined current and winding against the same provider
    # the inspector will read. A rejected edit must leave that page usable.
    trial = copy(state)
    trial.ideal_coil_inputs = {**state.ideal_coil_inputs, key: row}
    _reset_caches(trial)
    controls = lens_controls(trial, key)
    _finite(controls["ampere_turns"], "Coil excitation")
    _finite(controls["field_t"], "Axial field at the reference plane")
    state.ideal_coil_inputs[key] = row
    _reset_caches(state)


def set_coil_current(state, key, current_a):
    _coil_mode(state)
    current = _finite(current_a, "Signed series current (A)")
    row = dict(state.ideal_coil_inputs.get(key, {}))
    row.update(current_a=current, current_source="User")
    row.pop("pack_currents_a", None)
    _commit_coil_input(state, key, row)


def _validated_winding(turns, inner_diameter_mm, outer_diameter_mm, axial_intervals_mm):
    if isinstance(turns, bool) or not isinstance(turns, Integral) or turns <= 0:
        raise ValueError("Winding turns must be a positive integer")
    inner = _finite(inner_diameter_mm, "Winding inner diameter (mm)")
    outer = _finite(outer_diameter_mm, "Winding outer diameter (mm)")
    if not 0 < inner < outer:
        raise ValueError("Winding diameters require 0 < inner < outer")
    intervals = []
    for lo, hi in axial_intervals_mm:
        lo, hi = _finite(lo, "Start z (mm)"), _finite(hi, "End z (mm)")
        if not 0 <= lo < hi or (intervals and lo < intervals[-1][1]):
            raise ValueError("Winding intervals must be ordered and disjoint, with 0 <= start < end")
        intervals.append([lo, hi])
    if not intervals:
        raise ValueError("At least one winding interval is required")
    return int(turns), inner, outer, intervals


def set_coil_winding(state, key, winding_key, *, turns, inner_diameter_mm, outer_diameter_mm, axial_intervals_mm):
    _coil_mode(state)
    n, inner, outer, intervals = _validated_winding(turns, inner_diameter_mm, outer_diameter_mm, axial_intervals_mm)
    *_, windings = _coil_geometry(state, key)
    part = next((w for w in windings if w["key"] == winding_key), None)
    if part is None:
        raise ValueError(f"{key}: no winding named {winding_key}")
    original = _winding_controls(part)
    counts = original["interval_turn_counts"]
    if counts:
        if len(counts) != len(intervals):
            raise ValueError("Keep one axial interval per installed split winding")
        if any((n*c) % sum(counts) for c in counts):
            raise ValueError("The new turn count must preserve the installed integer split between winding intervals")
        counts = [n*c//sum(counts) for c in counts]
    row = dict(turns=n, inner_diameter_mm=inner, outer_diameter_mm=outer,
               axial_intervals_mm=intervals, interval_turn_counts=counts)
    candidate = dict(state.ideal_coil_inputs.get(key, {}))
    candidate["windings"] = {**candidate.get("windings", {}), winding_key: row}
    _commit_coil_input(state, key, candidate)
