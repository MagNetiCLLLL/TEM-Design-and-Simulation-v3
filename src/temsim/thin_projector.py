"""Receiver-specific post-specimen settings for the thin-lens instrument."""
from __future__ import annotations

import math
import tomllib

from temsim import input_io
from temsim.paths import OPERATING_MODE_CONFIG_ROOT


PROJECTOR_KEYS = ("diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")
POSTFIELD = "objective_postfield"
# This optical calibration references the centre of the original 5 nm foil.
# Thickness edits move its lower face without moving the entrance or the lenses.
_REFERENCE_DEPTH_MM = 2.5e-6
SETTINGS = ("stem_diffraction", "camera_diffraction", "camera_imaging", "screen_diffraction", "screen_imaging")


def supports_thin_projector(state):
    """The post-specimen calibration depends only on hardware and beam energy."""
    if (getattr(state, "simulation_mode", None) != "ideal_thin"
            or float(state.beam_voltage_kv) != 300.):
        return False
    paths = dict(getattr(getattr(state, "_resolved_assembly", None), "selected_module_paths", ()))
    return (str(paths.get("column")).replace(chr(92), "/") == "column/C3_ProbeCorrector.toml"
            and str(paths.get("project_and_recording_system")).replace(chr(92), "/")
            == "project_and_recording_system/NoEnergyFilter.toml"
            and "beam_blanker" not in paths)


def applied_receiver(state):
    if state.fluorescent_screen.inserted:
        return "screen"
    if state.camera.inserted:
        return "camera"
    return "stem"


def _settings(state, preset):
    if not supports_thin_projector(state) or preset not in SETTINGS:
        raise ValueError("This thin projector requires 300 kV, C3 + Probe Corrector and no energy filter")
    with input_io.open_input(OPERATING_MODE_CONFIG_ROOT / "thin_projector.toml") as stream:
        row = tomllib.load(stream)[preset]
    target = state.camera if preset.startswith("camera") else state.fluorescent_screen
    object_z = float(state.sample.upper_surface_z_mm) + _REFERENCE_DEPTH_MM
    z = [object_z, *(state.thin_lens_planes[k]["z_mm"] for k in PROJECTOR_KEYS), target.z_mm]
    reference = [1599.2, 1896.9, 2066.9, 2246.9, 2449.4, row["receiver_z_mm"]]
    if any(not math.isclose(a, b, rel_tol=0., abs_tol=1.e-7) for a, b in zip(z, reference)):
        raise ValueError("Thin projection plane positions changed. Recalibrate this column first.")
    if len(row["post_f_mm"]) != 1 or len(row["post_offset_mm"]) != 1 or len(row["lens_f_mm"]) != 4:
        raise ValueError("Expected one objective post-field and four projector lens powers")
    if not all(math.isfinite(v) and v > 0. for v in (*row["post_f_mm"], *row["lens_f_mm"])):
        raise ValueError("Thin focal lengths must be finite and positive")
    if not 0. < row["post_offset_mm"][0] < 10.:
        raise ValueError("Objective post-field must lie in the downstream objective region")
    return row, object_z


def apply_thin_projector(state, preset, *, initialize_objective=False):
    """Change projection only. A preset names an optical target, never an insertion command."""
    from temsim.editable_optics import _reset_caches
    from temsim.physics.core import electron

    settings, object_z = _settings(state, preset)
    charge, momentum, _ = electron(state)
    planes = dict(state.thin_lens_planes)

    def excitation(row, focal_mm):
        return abs(2 * momentum / charge) * 1000 / math.sqrt(focal_mm * row["second_moment_mm"])

    # Establish the fixed exit sheet once for a new instrument. Never
    # derive a new exit field from a later edit of the objective pre-field.
    post_z = object_z + settings["post_offset_mm"][0]
    post_f = settings["post_f_mm"][0]
    changed = PROJECTOR_KEYS
    if initialize_objective:
        post = dict(planes["objective_lens"])
        post["z_mm"] = post_z
        post["field_t"] = excitation(post, post_f)
        planes[POSTFIELD] = post
        changed = (POSTFIELD, *PROJECTOR_KEYS)
    else:
        post = planes.get(POSTFIELD)
        if (post is None or not math.isclose(post["z_mm"], post_z, rel_tol=0., abs_tol=1.e-7)
                or not math.isclose(post["field_t"], excitation(post, post_f), rel_tol=1.e-10)):
            raise ValueError("The objective exit field differs from this calibration. "
                             "Restore the calibrated objective exit field before switching projection.")
    for key, f_mm in zip(PROJECTOR_KEYS, settings["lens_f_mm"], strict=True):
        planes[key] = dict(planes[key], field_t=excitation(planes[key], f_mm))
    state.thin_lens_planes = planes
    state.projector_mode = "image" if preset.endswith("_imaging") else "diffraction"
    _reset_caches(state)
    return changed


def objective_exit_action(state, owner, charge, momentum):
    from temsim.lens_pose import lens_pose_registration
    from temsim.physics.thin_optics import ThinOpticalAction
    plane = state.thin_lens_planes[POSTFIELD]
    z = float(plane["z_mm"])
    field = float(plane["field_t"])
    square = float(plane["second_moment_mm"])
    if not z > state.sample.z_mm or not square > 0:
        raise ValueError("Invalid thin objective post-field plane")
    factor = charge / (2 * momentum)
    return ThinOpticalAction(POSTFIELD, owner, z * 1.e-3, lens_pose_registration(state, owner),
                             factor**2 * field**2 * square * .001,
                             -factor * field * float(plane["first_moment_mm"]) * .001,
                             native_reference_z_mm=z)
