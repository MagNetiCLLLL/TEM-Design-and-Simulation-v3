"""Receiver-specific post-specimen settings for the thin Normal instrument."""
from __future__ import annotations

from copy import deepcopy
import math
import tomllib

from temsim import input_io
from temsim.paths import OPERATING_MODE_CONFIG_ROOT


PROJECTOR_KEYS = ("diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")
POSTFIELD = "objective_postfield"
SETTINGS = ("stem_diffraction", "camera_diffraction", "camera_imaging", "screen_diffraction", "screen_imaging")


def supports_thin_projector(state):
    """Scope these calibrations to their installed column, energy and illumination."""
    if (getattr(state, "simulation_mode", None) != "ideal_thin"
            or getattr(state, "illumination_mode", None) != "STEM"
            or getattr(state, "nanoprobe_range", None) != "normal"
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
        raise ValueError("This thin projector requires 300 kV Normal, C3 + Probe Corrector and no energy filter")
    with input_io.open_input(OPERATING_MODE_CONFIG_ROOT / "thin_projector.toml") as stream:
        row = tomllib.load(stream)[preset]
    target = state.camera if preset.startswith("camera") else state.fluorescent_screen
    z = [state.sample.z_mm, *(state.thin_lens_planes[k]["z_mm"] for k in PROJECTOR_KEYS), target.z_mm]
    reference = [1599.2, 1896.9, 2066.9, 2246.9, 2449.4, row["receiver_z_mm"]]
    if any(not math.isclose(a, b, rel_tol=0., abs_tol=1.e-7) for a, b in zip(z, reference)):
        raise ValueError("Thin projection plane positions changed. Recalibrate this column first.")
    if len(row["post_f_mm"]) != 1 or len(row["post_offset_mm"]) != 1 or len(row["lens_f_mm"]) != 4:
        raise ValueError("Expected one objective post-field and four projector lens powers")
    if not all(math.isfinite(v) and v > 0. for v in (*row["post_f_mm"], *row["lens_f_mm"])):
        raise ValueError("Thin focal lengths must be finite and positive")
    if not 0. < row["post_offset_mm"][0] < 10.:
        raise ValueError("Objective post-field must lie in the downstream objective region")
    return row


def apply_thin_projector(state, preset):
    """Set only the exit field, projector, downstream scan compensation and receiver."""
    from temsim.editable_optics import _reset_caches
    from temsim.physics.core import electron

    settings = _settings(state, preset)
    charge, momentum, _ = electron(state)
    planes = deepcopy(state.thin_lens_planes)
    post = dict(planes["objective_lens"])
    post["z_mm"] = float(state.sample.z_mm) + settings["post_offset_mm"][0]
    planes[POSTFIELD] = post
    # Use the existing lens's unit profile. Capture B and both moments, so
    # energy changes in the traced beam retain their physical magnetic scaling.
    for key, f_mm in zip((POSTFIELD, *PROJECTOR_KEYS),
                         (*settings["post_f_mm"], *settings["lens_f_mm"]), strict=True):
        row = planes[key]
        row["field_t"] = abs(2 * momentum / charge) * 1000 / math.sqrt(f_mm * row["second_moment_mm"])
    receiver, mode = preset.split("_")
    state.thin_lens_planes = planes
    state.projector_mode = "image" if mode == "imaging" else "diffraction"
    for detector in state.stem_detectors:
        detector.inserted = detector.readout_enabled = receiver == "stem"
    state.fluorescent_screen.inserted = receiver == "screen"
    state.camera.inserted = receiver == "camera"
    # The legacy descan ramp was calibrated for a different relay. Hold its
    # DC alignment and preserve all incident AC scan settings.
    state.descan_deflector.scan_enabled = False
    _reset_caches(state)
    return (POSTFIELD, *PROJECTOR_KEYS)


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
