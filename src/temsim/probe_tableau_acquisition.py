"""Acquire tilted finite-source probe images with the physical entrance deflectors."""
from hashlib import sha256
import numpy as np

from temsim import input_io
from temsim.instrument_snapshot import capture_instrument_snapshot
from temsim.optics.probe_tableau import focus_images, gold_field
from temsim.physics.beam_steering_calibration import (
    BeamSteeringCalibrator, apply_beam_steering_solution, capture_beam_steering_reference,
)
from temsim.probe_correction_trials import WindingTrials, specimen_frame
from temsim.simulation_pipeline import calculate_particle_section


def column_images(snapshot, plan, cancelled=lambda: False):
    source = WindingTrials(snapshot, None, 1., cancelled)
    baseline = source.observe(np.zeros(0))
    state = source.seed.state_snapshot
    with input_io.input_scope(state):
        return _acquire(state, snapshot.physical_digest, plan, source.seed, baseline, cancelled)


def _acquire(state, digest, plan, seed, baseline, cancelled):
    surface = float(state.sample.upper_surface_z_mm)
    baseline_current = float(baseline.current_na.sum())
    working = capture_instrument_snapshot(state)
    target = gold_field(plan["roi_pixels"], plan["pixel_nm"])
    frames = []
    calibrator = None
    for i, pair in enumerate(plan["pairs"]):
        if cancelled():
            raise InterruptedError("Acquisition cancelled.")
        requested = np.asarray(pair["tilt_mrad"])
        frame = baseline
        if requested.any():
            if calibrator is None:
                # Section results retain original gun data but do not carry the
                # full-column GUI calculation manifest required for checkpoint reuse.
                centre = np.average(baseline.xy_nm, axis=0, weights=baseline.current_na)
                nearest = np.argmin(np.linalg.norm(baseline.xy_nm-centre, axis=1))
                ref = capture_beam_steering_reference(state, gun_trace=seed.simulation.gun_trace,
                                                      source_state=seed.state_snapshot,
                                                      ray_id=int(baseline.ids[nearest]), target_z_mm=surface,
                                                      maximum_step_mm=state.step_mm, cancelled=cancelled)
                calibrator = BeamSteeringCalibrator(state, ref, target_z_mm=surface,
                                                    maximum_step_mm=state.step_mm, cancelled=cancelled)
            try:
                sol = calibrator.solve(kind="tilt", x=requested[0]*.001, y=requested[1]*.001,
                                       cancelled=cancelled)
            except ValueError as exc:
                raise ValueError(f"Tilt {i+1} at {requested} mrad: {exc}") from exc
            trial = working.restore()
            apply_beam_steering_solution(trial, sol)
            trial._tuning_cancelled = cancelled
            result = calculate_particle_section(trial, target_z_mm=surface,
                component_keys=(trial.beam_deflector.key,), existing_result=seed, acquire_stem=False)
            frame = specimen_frame(result, trial)
            del result
            pair.update(drives_mrad=list(sol.drives_mrad), steering_residual=list(sol.residual),
                        reference_electron_id=sol.reference.ray_id)
        current = float(frame.current_na.sum())
        w = frame.current_na/current
        mean = w @ frame.slopes
        pair.update(requested_tilt_mrad=requested.tolist(), tilt_mrad=(mean*1000).tolist(),
                    centroid_nm=(w @ frame.xy_nm).tolist(), transmitted_nA=current, arrivals=len(w),
                    source_current_sha256=sha256(frame.ids.astype("<i8").tobytes() +
                                                frame.current_na.astype("<f8").tobytes()).hexdigest(),
                    pupil_xy_mrad_weight=np.column_stack(((frame.slopes-mean)*1000,w)).tolist())
        try:
            frames.append(focus_images(frame.xy_nm, frame.slopes, w, pair, target, plan["pixel_nm"],
                                       flux_scale=current/baseline_current))
        except ValueError as exc:
            raise ValueError(f"Tilt {i+1}: {exc}") from exc
    plan.update(origin="editable column with calibrated beam tilt", pupil="measured per tilt",
                voltage_kv=float(state.beam_voltage_kv), instrument_digest=digest, specimen_z_mm=surface,
                emitted=len(seed.simulation.gun_trace.exit_bundle.weight), relative_intensity_unit_nA=baseline_current,
                acquisition="Actual finite source, upper-surface arrivals, calibrated entrance deflectors. "
                            "Linear local focus diversity and geometrical thin Au mass contrast.")
    return frames
