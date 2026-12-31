"""Recompute first-hit detector currents for all thin Normal projector presets.

From the project root with PYTHONPATH=src, use the GUI Preview defaults.
The optional NPZ supplies the incident beam for the separate Si [110] scan.

    python -m tools.validate_thin_projection --npz run/incident.npz
    python -m tools.validate_thin_df scatter run/incident.npz run/channels
    python -m tools.validate_thin_df count run/channels run/readout

For the static tuning reference with AC scanning off, run

    python -m tools.validate_thin_projection --tuning --rays 1024

The default check uses the GUI particle pipeline including scan calibration
at the preview pixel. It traces the gun once and compares each preset with
the STEM incident beam. Its JSON report contains ray counts and source-
weighted currents without specimen scattering. The maximum
absolute changes at the specimen centre use metres for x, y and radians
for tx, ty. A pass requires unchanged illumination, downstream count and
current conservation, and zero post-specimen wall stops.
"""
from __future__ import annotations

import argparse
from functools import partial
import json
from pathlib import Path

import numpy as np

from temsim.detector.particle_readout import measure_particle_detectors
from temsim.physics.beam_current import effective_source_current_a
from temsim.physics.column_wall import COLUMN_WALL_KEY
from temsim.physics.optical_tuning import DEFAULT_TUNING_SOURCE_PARTICLES
from temsim.physics.simulation import run
from temsim.simulation_pipeline import calculate_particle_section
from temsim.thin_projector import SETTINGS, apply_thin_projector

if __package__:
    from .validate_thin_normal import measurements, thin_normal_state
else:
    from validate_thin_normal import measurements, thin_normal_state


def _save_incident(path, state, beam):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        np.savez_compressed(stream, id=beam.source_ray_id, x_m=beam.x[-1], y_m=beam.y[-1],
                            tx_rad=beam.tx[-1], ty_rad=beam.ty[-1], alive=beam.alive,
                            weight=beam.ray_weight, energy_offset_ev=beam.energy_offset_ev,
                            z_mm=beam.z[-1], current_na=1.e9 * effective_source_current_a(state),
                            voltage_kv=state.beam_voltage_kv)


def _incident_difference(reference, beam):
    """Compare identities, survival and specimen-centre coordinates in source order."""
    for name in ("source_ray_id", "alive", "ray_weight", "energy_offset_ev", "z"):
        if not np.array_equal(getattr(reference, name), getattr(beam, name), equal_nan=True):
            raise ValueError(f"Projector changed incident {name}")
    return {name: float(np.max(np.abs(getattr(beam, name)[-1, beam.alive]
                                      - getattr(reference, name)[-1, beam.alive])))
            for name in ("x", "y", "tx", "ty")}


def detector_budget(state, result):
    """Partition every sample arrival by its first downstream stop, or free exit."""
    beam = result.incident
    branch = result.branches["000"]
    if (not np.array_equal(beam.source_ray_id, branch.source_ray_id)
            or not np.array_equal(beam.ray_weight, branch.ray_weight)
            or np.any(branch.alive & ~beam.alive)):
        raise ValueError("Invalid downstream source lineage")
    weights = np.asarray(beam.ray_weight, float)
    current_na = 1.e9 * effective_source_current_a(state) / weights.sum()

    def bucket(mask):
        return dict(rays=int(mask.sum()), current_na=float(current_na * weights[mask].sum()))

    keys = np.asarray(branch.blocked_key, dtype=str)
    stopped = beam.alive & ~branch.alive
    detectors = {}
    for plane in state.recording_planes:
        hit = stopped & (keys == plane.key)
        if hit.any() and (not plane.inserted
                          or not np.allclose(branch.blocked_z[hit], plane.z_mm, rtol=0., atol=1.e-8)):
            raise ValueError(f"Invalid stop location for {plane.key}")
        detectors[plane.key] = dict(z_mm=plane.z_mm, inserted=bool(plane.inserted), **bucket(hit))

    losses = {str(key): bucket(stopped & (keys == key))
              for key in sorted((set(keys[stopped]) | {COLUMN_WALL_KEY}) - detectors.keys())}
    free = bucket(beam.alive & branch.alive)
    outgoing = [*detectors.values(), *losses.values(), free]
    incident = bucket(beam.alive)
    ray_error = sum(item["rays"] for item in outgoing) - incident["rays"]
    current_error = sum(item["current_na"] for item in outgoing) - incident["current_na"]
    if ray_error or abs(current_error) > 1.e-10 * max(1., incident["current_na"]):
        raise ValueError("Post-specimen ray count or current failed conservation")
    return dict(detectors=detectors, losses=losses, free_exit=free,
                end_z_mm=float(branch.z[-1]), ray_error=ray_error, current_error_na=current_error)


def insert_test_receiver(state, receiver):
    """Configure a dedicated interception test separately from the optical preset."""
    if receiver not in ("stem", "screen", "camera"):
        raise ValueError("Unknown interception test receiver")
    for plane in state.stem_detectors:
        plane.inserted = plane.readout_enabled = receiver == "stem"
    state.fluorescent_screen.inserted = receiver == "screen"
    state.camera.inserted = receiver == "camera"


def validate(make_state, npz=None, *, tuning=False):
    first_section = None
    reference = None
    presets = {}
    for preset in SETTINGS:
        state = make_state()
        apply_thin_projector(state, preset)
        insert_test_receiver(state, preset.split("_")[0])
        if tuning:
            result = run(state, optical_only=True, existing_simulation=reference)
        else:
            # A plain optical run skips the AC drive calibration at the current
            # pixel. Follow the same particle request as CalculationController.
            section = calculate_particle_section(state, existing_result=first_section,
                                                 acquire_stem=False)
            if first_section is None:
                first_section = section
            result = section.simulation
            if result.metrics["sample_scattering_applied"]:
                raise ValueError("This first-hit comparison requires an open-beam reference")
        if reference is None:
            reference = result
            incident = measurements(state, result)
            incident = {k: v for k, v in incident.items() if not k.startswith("downstream_")}
            incident["source_current_na"] = 1.e9 * effective_source_current_a(state)
            incident["ac_scan_enabled"] = bool(state.ac_deflector.scan_enabled)
            if not incident["sample_count"]:
                raise ValueError("No rays reached the specimen")
            beam = result.incident
            incident["centroid_nm"] = [float(np.average(component[-1, beam.alive],
                                                        weights=beam.ray_weight[beam.alive]) * 1.e9)
                                       for component in (beam.x, beam.y)]
            if npz is not None:
                _save_incident(npz, state, result.incident)
        diff = _incident_difference(reference.incident, result.incident)
        budget = detector_budget(state, result)
        if not tuning:
            for signal in measure_particle_detectors(section):
                hit = budget["detectors"][signal.key]
                hit.update(status=signal.status, electrons_per_second=signal.electrons_per_second)
                if hit["inserted"] and (signal.status != "AVAILABLE"
                                        or not np.isclose(signal.current_pa, hit["current_na"] * 1.e3)):
                    raise ValueError(f"GUI current disagrees with first hits on {signal.key}")
            budget["gun_reused"] = result.metrics["section_gun_reused"]
        presets[preset] = dict(incident_cache=result.metrics["column_segment_cache"]["mode"],
                               max_incident_delta=diff, **budget)
    passed = all(not any(row["max_incident_delta"].values())
                 and not row["losses"][COLUMN_WALL_KEY]["rays"] for row in presets.values())
    return dict(gui_preview=not tuning, specimen_scattering=False, incident=incident,
                presets=presets, passed=passed)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--rays", type=int, default=DEFAULT_TUNING_SOURCE_PARTICLES,
                        help="Source ray count, fixed at 1024 in GUI Preview")
    parser.add_argument("--npz", type=Path, help="Write fresh incident rays for validate_thin_df")
    parser.add_argument("--tuning", action="store_true",
                        help="Disable the GUI Preview AC scan command as in validate_thin_normal")
    args = parser.parse_args()
    if args.rays < DEFAULT_TUNING_SOURCE_PARTICLES or args.rays % 2:
        parser.error(f"--rays must be even and at least {DEFAULT_TUNING_SOURCE_PARTICLES}")
    if args.npz is not None and args.npz.exists():
        parser.error("Choose a new output path for the incident rays")
    if not args.tuning:
        if args.rays != 1024:
            parser.error("GUI Preview requires 1024 rays. Use --tuning for another count.")
        if __package__:
            from .validate_thin_df import _preview
        else:
            from validate_thin_df import _preview
        make_state = _preview
    else:
        make_state = partial(thin_normal_state, args.rays)
    report = validate(make_state, args.npz, tuning=args.tuning)
    print(json.dumps(report, indent=2, allow_nan=False))
    if not report["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
