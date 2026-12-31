"""Validated presentation settings for the last completed editable calculation."""
from __future__ import annotations

import tomllib

from temsim.immutable_json import json_digest
from temsim.operating_modes import operating_catalog_key
from temsim.paths import OPERATING_MODE_CONFIG_ROOT


def initialize_thin_editor(state, catalog, selection, *, apply_preset=True):
    """Use the same initial instrument for GUI startup, fallback and preparation."""
    from temsim.column.state_layout import apply_physical_layout_to_state
    from temsim.editable_optics import select_optics_mode
    from temsim.operating_modes import apply_operating_mode_pair, condenser_mode_key, initialize_editor_settings
    assembly = catalog.apply(state, selection)
    select_optics_mode(state, "thin")
    if apply_preset:
        initialize_editor_settings(state)
        projection = "imaging" if state.projector_mode == "image" else "diffraction"
        apply_operating_mode_pair(state, condenser_mode_key(state), projection,
                                  column_name=selection.column, recording_name=selection.recording)
        apply_physical_layout_to_state(state)
    return assembly


def preset_identity(method, root=None):
    """Identify the active editor's initial optics, independently of widget code."""
    root = root or OPERATING_MODE_CONFIG_ROOT
    with (root / "catalog.toml").open("rb") as stream:
        catalog = tomllib.load(stream)
    settings = {"method": method, "defaults": catalog.get("editor_defaults", {}).get(method)}
    from temsim.editor_illumination import FILES
    if method in FILES:
        illumination = root / FILES[method]
        if illumination.is_file():
            with illumination.open("rb") as stream:
                settings["illumination"] = tomllib.load(stream)
    if method == "ideal_coil":
        from temsim.coil_projector import FILE
        projector = root / FILE
        if projector.is_file():
            with projector.open("rb") as stream:
                settings["projector"] = tomllib.load(stream)
    if method == "ideal_thin":
        settings["points"] = {
            name: {key: point.get(key) for key in ("compatible_columns", "lenses", "hexapoles_off")}
            for name, point in catalog.get("thin_lens_working_points", {}).items()
        }
        with (root / "thin_defaults.toml").open("rb") as stream:
            settings["planes"] = tomllib.load(stream)
        projector = root / "thin_projector.toml"
        if projector.is_file():
            with projector.open("rb") as stream:
                settings["projector"] = tomllib.load(stream)
    return json_digest(settings)


def editor_settings(state):
    """Preview has its own sampling. Preserve the high-accuracy inputs separately."""
    method = operating_catalog_key(state)
    if method not in ("ideal_thin", "ideal_coil"):
        return None
    return dict(method=method, presets=preset_identity(method),
                rays=int(state.electron_gun.ray_count), step_mm=float(state.step_mm),
                history_step_mm=float(state.history_step_mm))


def restore_editor_sampling(state, settings):
    """Apply only to the live editor copy, never the executed simulation."""
    if settings["method"] != operating_catalog_key(state):
        raise ValueError("Startup result belongs to a different optical method")
    gun = state.electron_gun
    emitter = getattr(gun, "emitter", gun)
    if any(getattr(emitter, k, None) is not None for k in ("cdf_quadrature", "quadrature")):
        if int(emitter.ray_count) != settings["rays"]:
            raise ValueError("Startup settings do not match the emitter quadrature")
    else:
        emitter.ray_count = settings["rays"]
    state.step_mm = settings["step_mm"]
    state.history_step_mm = settings["history_step_mm"]
    gun.validate()
