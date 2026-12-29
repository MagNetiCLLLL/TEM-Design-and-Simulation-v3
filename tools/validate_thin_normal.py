"""Recompute the default 300 kV thin Normal column from the physical FEG.

Run with PYTHONPATH=src and the project interpreter. No result archives or
other lens methods are used. Currents refer to classical optical-reference
rays without material scattering. Distances refer to the tip unless noted.

Calibration recipe for the default 1,024-ray population:

* Fit the incident slope versus radius at C1 inside the 99% current radius.
  Relay its edge to -48.75 um at C2 and -50 um at the aperture. This uses
  the local thin kick 1/f = (incoming slope - outgoing slope) / ray height.
* Aim C3 at Z = 1068 mm. Use a weak 4 m adapter and focus TL22 at 1215 mm.
  Focus TL12 at 1420 mm and recollimate with Mini. Set the TL21 and TL12
  powers by the height needed at Mini for the desired convergence.
* Solve the Mini height and objective strength against the energy-dependent
  transmitted bundle for a 30 mrad current-containment angle (95%) and
  zero radial position-slope covariance at the upper specimen surface.
  Hold all fields fixed when checking a different population.
"""
from __future__ import annotations

import argparse
import json

import numpy as np

from temsim.assembly.catalog import AssemblyCatalog
from temsim.column.state_layout import apply_physical_layout_to_state
from temsim.editable_optics import select_optics_mode
from temsim.operating_modes import apply_operating_mode_pair, initialize_editor_settings
from temsim.optics.column import default_state
from temsim.optics.relative_crossovers import branch_relative_crossover_report
from temsim.physics.beam_current import effective_source_current_a
from temsim.physics.beam_statistics import _weighted_quantile, transverse_beam_statistics
from temsim.physics.optical_tuning import DEFAULT_TUNING_SOURCE_PARTICLES, prepare_tuning_snapshot
from temsim.physics.simulation import run
from temsim.physics.thin_optics import capture_thin_actions


def thin_normal_state(count):
    catalog = AssemblyCatalog()
    selection = catalog.default_selection()
    state = default_state()
    catalog.apply(state, selection)
    select_optics_mode(state, "thin")
    initialize_editor_settings(state)
    apply_operating_mode_pair(state, "nano_probe", "diffraction",
                              column_name=selection.column, recording_name=selection.recording)
    apply_physical_layout_to_state(state)
    state.electron_gun.emitter.ray_count = count
    prepare_tuning_snapshot(state, "Preview")
    return state


def _spot(x, y, tx, ty, alive, weights):
    alive = alive & (weights > 0)
    if not np.any(alive):
        return None
    stats = transverse_beam_statistics(x, y, tx, ty, alive=alive, weights=weights)
    radius = np.hypot(x[alive] - stats.mean_x_m, y[alive] - stats.mean_y_m)
    return dict(d50_nm=2e9 * _weighted_quantile(radius, weights[alive], .5),
                d95_nm=2e9 * stats.radius_95_m,
                alpha95_mrad=stats.convergence_95_mrad,
                rms_waist_offset_nm=stats.waist_offset_m * 1e9)


def _losses(branch, admitted):
    stops = {}
    keys = np.asarray(branch.blocked_key, dtype=str)
    for key in sorted(set(keys[admitted & ~branch.alive])):
        locations = branch.blocked_z[admitted & ~branch.alive & (keys == key)]
        stops[key] = dict(rays=len(locations), first_z_mm=float(locations.min()),
                          last_z_mm=float(locations.max()))
    return stops


def measurements(state, simulation):
    beam = simulation.incident
    weights = np.asarray(beam.ray_weight)
    gun = simulation.gun_trace.exit_bundle
    c2 = state.condenser_aperture_2
    plane, = np.flatnonzero(beam.z == c2.z_mm)
    before = ~np.isfinite(beam.blocked_z) | (beam.blocked_z >= c2.z_mm)
    after = ~np.isfinite(beam.blocked_z) | (beam.blocked_z > c2.z_mm)
    radius = np.hypot(beam.x[plane] - c2.offset_x_mm * 1e-3,
                      beam.y[plane] - c2.offset_y_mm * 1e-3)
    topology = branch_relative_crossover_report(state, beam)
    surface = float(state.sample.upper_surface_z_mm)
    actions = capture_thin_actions(state)
    focus = [a for a in actions if a.power_m1 and a.z_mm < surface]
    # The final interval is a drift from the objective sheet. Translate
    # the terminal checkpoint back from specimen centre to its upper face.
    if any(surface <= a.z_mm <= beam.z[-1] for a in actions):
        raise ValueError("An optical action interrupts the surface drift")
    dz = (surface - beam.z[-1]) * 1e-3
    tx, ty = beam.tx[-1], beam.ty[-1]
    return dict(
        model=state.simulation_mode, beam_voltage_kv=state.beam_voltage_kv,
        surface_z_mm=surface, centre_z_mm=float(beam.z[-1]),
        emitted=len(gun.alive), gun_exit=int(gun.alive.sum()),
        c2_aperture_um=2e3 * c2.radius_mm,
        c2_arrivals=int(before.sum()), c2_pass=int(after.sum()),
        c2_incident_r95_um=1e6 * _weighted_quantile(radius[before], weights[before], .95)
        if np.any(before) else None,
        incident_stops=_losses(beam, gun.alive),
        sample_count=int(beam.alive.sum()),
        sample_current_na=1e9 * effective_source_current_a(state) * weights[beam.alive].sum() / weights.sum(),
        sample_transmission=float(weights[beam.alive].sum() / weights.sum()),
        surface=_spot(beam.x[-1] + tx * dz, beam.y[-1] + ty * dz, tx, ty, beam.alive, weights),
        centre=_spot(beam.x[-1], beam.y[-1], tx, ty, beam.alive, weights),
        crossover_status=topology["status"],
        crossover_z_mm={key: row["waist_z_mm"] for key, row in topology["intervals"].items()},
        lens_data={a.key: dict(z_mm=a.z_mm, f_mm=1e3 / a.power_m1,
                               field_t=state.thin_lens_planes[a.key]["field_t"])
                   for a in focus},
        downstream_stops=_losses(simulation.branches["000"], beam.alive),
        downstream_end_z_mm=float(simulation.branches["000"].z[-1]),
        downstream_survivors=int(simulation.branches["000"].alive.sum()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rays", type=int, default=DEFAULT_TUNING_SOURCE_PARTICLES)
    args = parser.parse_args()
    if args.rays < DEFAULT_TUNING_SOURCE_PARTICLES or args.rays % 2:
        parser.error(f"--rays must be even and at least {DEFAULT_TUNING_SOURCE_PARTICLES}")
    state = thin_normal_state(args.rays)
    result = run(state, optical_only=True)
    print(json.dumps(measurements(state, result), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
