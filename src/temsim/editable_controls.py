"""Operating controls for callers that switch executors on one physical column.

The active values stay on their hardware objects. Only inactive controls are
stored. Geometry, placements, field solutions and results never enter a shelf.
"""
from copy import deepcopy
from math import isfinite


_STATE = {
    "illumination_mode", "nanoprobe_range", "projector_mode", "column_current_limit_percent",
    "step_mm", "history_step_mm", "acceleration_enabled", "acceleration_backend",
    "objective_coupled", "c2c3_crossover_required", "wobble_observation_plane_key",
    "wobble_custom_observation_z_mm", "virtual_observation_z_mm",
}
_DEVICE = {
    "enabled", "inserted", "readout_enabled", "centre_offset_x_mm", "centre_offset_y_mm",
    "cs_mm", "cc_mm", "strength_x_percent", "strength_y_percent", "strength_m3",
    "orientation_rad", "strength_m2", "strength_m4", "gradient_t_per_m", "rotation_deg",
    "matched_energy_ev", "requested_pass_window_ev", "electric_field_v_per_m",
    "electric_quadrupole_gradient_v_per_m2", "magnetic_field_mt", "gap_um", "centre_offset_um",
    "trace_step_mm", "drift_step_mm", "history_step_mm",
}
_APERTURE = {"radius_mm", "offset_x_mm", "offset_y_mm"}
_SAMPLE = {"scan_origin_x_nm", "scan_origin_y_nm", "wave_defocus_nm", "wave_grid_pixels",
           "wave_field_of_view_angstrom", "wave_objective_aperture_strategy", "wave_bandwidth_fraction"}
_GUN = {
    "emission_current_na", "emission_energy_ev", "minimum_kinetic_energy_ev",
    "virtual_source_fwhm_nm", "angular_rms_mrad", "angular_cutoff_mrad",
    "energy_spread_fwhm_ev", "young_decay_width_ev", "boersch_sigma_ev",
    "energy_half_range_ev", "ray_count", "work_function_ev", "vacuum_pa",
    "cathode_temperature_k", "richardson_constant_a_cm2_k2", "extraction_field_scale",
    "high_tension_kv", "exit_anode_potential_kv", "voltage_reference",
    "beam_blanked", "enabled", "gradient_t_per_m", "rotation_deg",
}
_TIP_MODELS = {"sampling", "quadrature", "cdf_quadrature", "coherence", "surface_model"}


def _controls(key):
    if key == "simulation":
        return _STATE
    if key == "sample":
        return _SAMPLE
    if "aperture" in key:
        return _APERTURE | {"enabled"}
    return _DEVICE


def _gun_controls(key):
    from temsim.component_keys import FEG_ELECTROSTATIC_LENS, THERMIONIC_GUN_LENS
    # Gun lens voltage and coils already have a separate steering shelf.
    fields = _GUN if key in (FEG_ELECTROSTATIC_LENS, THERMIONIC_GUN_LENS) else _GUN | {"voltage_kv"}
    return fields | _APERTURE if "aperture" in key else fields


def _gun_rows(state):
    yield from state.electron_gun.to_dict()["components"].items()
    for profile in state.electron_gun_profiles.values():
        yield from profile.get("components", {}).items()


def _gun_row(key, record):
    fields = _gun_controls(key) | _TIP_MODELS
    row = {name: value for name, value in record.items() if name in fields and value is not None}
    if "stages" in record:
        row["stage_fractions"] = [item["voltage_fraction"] for item in record["stages"]]
    return row


def capture_controls(state):
    from temsim.runtime_parameters import runtime_targets
    rows = {}
    for key, target in runtime_targets(state).items():
        values = vars(target.obj)
        row = {name: values[name] for name in sorted(_controls(key))
               if isinstance(values.get(name), (bool, float, int, str))}
        if row:
            rows[key] = row
    gun = {key: _gun_row(key, record) for key, record in _gun_rows(state)}
    return deepcopy({"devices": rows, "gun": gun,
                     "lens_intrinsic_aberrations": state.lens_intrinsic_aberrations,
                     "probe_service_percent": getattr(state, "probe_service_percent", {})})


def validate_controls(data):
    from temsim.optics.intrinsic_aberrations import validated_lens_aberrations
    from temsim.optics.probe_service import validated_percent_settings
    if (not isinstance(data, dict) or "devices" not in data or "gun" not in data
            or set(data) - {"devices", "gun", "lens_intrinsic_aberrations", "probe_service_percent"}):
        raise ValueError("Expected device and gun controls")
    validated_lens_aberrations(data.get("lens_intrinsic_aberrations", {}))
    validated_percent_settings(data.get("probe_service_percent", {}))
    for group, allowed in (("devices", _controls), ("gun", _gun_controls)):
        if not isinstance(data[group], dict):
            raise ValueError("Expected a table of optical controls")
        for key, row in data[group].items():
            if not isinstance(key, str) or not isinstance(row, dict):
                raise ValueError("Expected named optical controls")
            for name, value in row.items():
                if group == "gun" and name == "stage_fractions":
                    if not isinstance(value, list) or any(type(v) not in (float, int) or not 0 <= v <= 1 for v in value):
                        raise ValueError("Expected accelerator voltage fractions")
                    continue
                if group == "gun" and name in _TIP_MODELS and isinstance(value, dict):
                    continue
                if (name not in allowed(key) or not isinstance(value, (bool, float, int, str))
                        or (isinstance(value, float) and not isfinite(value))):
                    raise ValueError(f"Invalid optical control {key}.{name}")


def _defaults(state):
    from temsim.assembly.catalog import AssemblyCatalog
    from temsim.optics.column import default_state
    defaults = default_state()
    assembly = getattr(state, "_resolved_assembly", None)
    if assembly is not None and assembly != defaults._resolved_assembly:
        catalog = AssemblyCatalog(root=assembly.root)
        catalog.apply(defaults, catalog.selection_for_resolved(assembly))
    if state.electron_gun.type_key != defaults.electron_gun.type_key:
        defaults.select_electron_gun(state.electron_gun.type_key)
    return defaults


def exchange_controls(state, target):
    """Save the outgoing method before changing mode or applying a thin preset."""
    from temsim.optics.electron_gun import create_electron_gun
    from temsim.optics.electron_gun.field_emission import _restore_component_settings
    from temsim.runtime_parameters import runtime_targets
    from temsim.simulation_modes import capture_mode_settings

    profile = state.simulation_mode_profiles.get(target, {})
    incoming = profile.get("optical_controls")
    model_defaults = None
    if incoming is None:
        defaults = _defaults(state)
        incoming = capture_controls(defaults)
        model_defaults = capture_mode_settings(defaults)
    validate_controls(incoming)
    outgoing = capture_controls(state)
    targets = runtime_targets(state)
    state.lens_intrinsic_aberrations = deepcopy(incoming.get("lens_intrinsic_aberrations", {}))
    if incoming.get("probe_service_percent"):
        state.probe_service_percent = deepcopy(incoming["probe_service_percent"])
    else:
        vars(state).pop("probe_service_percent", None)
    for key, row in incoming["devices"].items():
        if key in targets:
            obj = targets[key].obj
            for field, value in row.items():
                if field in vars(obj):
                    setattr(obj, field, value)

    # The selected gun can change between method visits. Preserve commands
    # for inactive gun families without restoring any part dimensions.
    rows = dict(incoming["gun"])
    components = {c.key: c for c in state.electron_gun.base_components}
    for family in (state.electron_gun.type_key, *state.electron_gun_profiles):
        active = family == state.electron_gun.type_key
        records = components if active else state.electron_gun_profiles[family]["components"]
        if set(records) - rows.keys():
            for key, values in create_electron_gun(family).to_dict()["components"].items():
                rows.setdefault(key, _gun_row(key, values))
        for key, obj in records.items():
            row = dict(rows.get(key, {}))
            fractions = row.pop("stage_fractions", ())
            stages = getattr(obj, "stages", ()) if active else obj.get("stages", ())
            if len(fractions) == len(stages):
                for stage, fraction in zip(stages, fractions):
                    if active:
                        stage.voltage_fraction = fraction
                    else:
                        stage["voltage_fraction"] = fraction
            if not active:
                for field in _TIP_MODELS:
                    obj.pop(field, None)
                obj.update(deepcopy(row))
            elif obj is state.electron_gun.emitter:
                if hasattr(obj, "coherence"):
                    obj.coherence = None
                _restore_component_settings(obj, dict(row, key=key))
            else:
                for field, value in row.items():
                    if field in vars(obj):
                        setattr(obj, field, value)
    return outgoing, model_defaults
