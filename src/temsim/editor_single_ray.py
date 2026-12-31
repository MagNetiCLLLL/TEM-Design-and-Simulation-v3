"""Launch one explicit particle through the active Thin Lens or Ideal Coil column."""

from __future__ import annotations

import math

import numpy as np

from temsim import input_io, single_ray_segments
from temsim.optics.electron_gun.base import EmissionBundle
from temsim.physics.particle_sections import _trace_segment, section_limits
from temsim.simulation_modes import is_thin, is_unified


def _emission(gun, launch):
    from temsim.optics.electron_gun.tip_curvature import curve_bundle
    from temsim.optics.electron_gun.tracing import _diagnostic_emission

    theta = math.radians(float(launch["polar_deg"]))
    phi = math.radians(float(launch["azimuth_deg"]))
    if not 0 <= theta < math.pi / 2:
        raise ValueError("The column requires a forward emission angle in [0, 90) degrees")
    slope = math.tan(theta)
    bundle = EmissionBundle(
        np.array([float(launch["x_nm"]) * 1e-9]),
        np.array([float(launch["y_nm"]) * 1e-9]),
        np.array([slope * math.cos(phi)]),
        np.array([slope * math.sin(phi)]),
        np.array([float(launch["energy_ev"]) - gun.emitter.emission_energy_ev]),
        np.zeros(1), np.zeros(1, dtype=np.int64),
    )
    if hasattr(gun.emitter, "curvature_nm_inv"):
        bundle = curve_bundle(bundle, gun.emitter)
    return _diagnostic_emission(gun, bundle)


def _gun_trace(state, launch):
    from temsim.optics.electron_gun.source_policy import require_physical_gun_source
    from temsim.optics.electron_gun.tracing import _trace_feg_to_exit
    from temsim.physics.grounded_particle_step import gun_step_workers
    from temsim.physics.gun_field_environment import instrument_gun_field_context
    from temsim.vacuum import bind_gun_environment

    gun = state.electron_gun.validate()
    require_physical_gun_source(gun)
    bind_gun_environment(state)
    with instrument_gun_field_context(state), gun_step_workers():
        return _trace_feg_to_exit(gun, emitted_bundle=_emission(gun, launch))


def _gun_segment(state, launch, session, meta):
    if session is None:
        return _gun_trace(state, launch)
    from temsim.physics.emission_timing import resolve_emission_time_s
    from temsim.physics.particle_sections import gun_dependency_signature

    # This is the executed magnetic dependency, including all-Z copper
    # contributions, not a prefix guessed from the axial lens positions.
    gun_id = gun_dependency_signature(state)
    key = single_ray_segments.signature(meta["method"], gun_id, resolve_emission_time_s(state), launch)
    if gun_id and session.gun_key == key:
        meta["reused_segments"].append("gun")
        return session.gun
    session.gun_key = session.gun = None
    session.checkpoints.clear()
    gun = _gun_trace(state, launch)
    if gun_id:
        session.gun_key, session.gun = key, gun
    return gun


def _gun_stop_energy(state, xyz, launch):
    """Static electron work at the trace's terminal position, in eV."""
    from temsim.physics.gun_field_environment import instrument_gun_field_context
    with instrument_gun_field_context(state):
        field = state.electron_gun.electric_field
        potential = getattr(field, "potential_rise_v_at_global_positions",
                            field.potential_v_at_global_positions)
        start, stop = potential(xyz[[0, -1]] * .001)
        return max(0., float(launch["energy_ev"]) + stop - start)


def _material_paths(geometry, point, direction):
    """Straight-line material chords for a projected specimen response."""
    bounds = geometry.material_z_bounds_nm
    if bounds is None:
        return
    epsilon = 8 * geometry.epsilon_nm
    start, end = bounds
    position = point + direction * ((start - epsilon) / direction[2])
    while position[2] < end:
        region = geometry.region_at(position)
        limit = (end - position[2]) / direction[2]
        distance = geometry.next_region_boundary_distance_nm(
            position, direction, region, maximum_distance_nm=limit)
        if region is not None:
            yield region, (limit if distance is None else distance) + epsilon
        if distance is None:
            break
        position = position + direction * (distance + epsilon)


def _scatter(state, initial, energy, launch, meta):
    """Sample one projected, incoherent event history at the specimen plane.

    Use the finite specimen and support envelope for material intersection.
    Screened elastic collisions and the editor's exclusive Poisson loss
    channels act at the reference plane. No multislice intensity is a ray.
    """
    from copy import copy
    from temsim.specimen.elastic_transport import (
        ElasticTransportGeometry, elastic_scattering_rates_nm_inverse,
        rotate_direction_after_scatter, sample_screened_rutherford_angle,
    )
    from temsim.specimen.inelastic import real_inelastic_distribution
    from temsim.specimen.source import validate_sample_source

    validate_sample_source(state.sample)
    seed = int(launch.get("seed", getattr(state.sample, "eds_elastic_seed", 0)))
    rng = np.random.default_rng(seed)
    x, tx, y, ty, clock = initial
    direction = np.array([tx[0], ty[0], 1.])
    direction /= np.linalg.norm(direction)
    point = np.array([x[0], y[0], 0.]) * 1e9
    geometry = ElasticTransportGeometry.from_state(state)
    meta.update(sample_model="projected elastic + inelastic", sample_seed=seed,
                elastic_events=0, material_path_nm=0., interaction="no material")
    for region, distance in _material_paths(geometry, point, direction):
        if region.source_key != "sample":
            meta.update(sample_outcome="intercepted", interaction=region.source_key)
            return None
        meta["material_path_nm"] += float(distance)
        for number, rate in elastic_scattering_rates_nm_inverse(region.material, energy):
            count = int(rng.poisson(rate * distance))
            meta["elastic_events"] += count
            for _ in range(count):
                direction = rotate_direction_after_scatter(
                    direction, *sample_screened_rutherford_angle(rng, number, energy))
    if not meta["material_path_nm"]:
        return initial
    if direction[2] <= 0.:
        meta.update(sample_outcome="intercepted", interaction="backscattered")
        return None
    # Account for tilt and grazing edge intersections without editing the sample.
    local = copy(state)
    local.sample = copy(state.sample)
    local.sample.thickness_nm = meta["material_path_nm"]
    distribution = real_inelastic_distribution(local)
    meta["sample"] = distribution.material_name
    draw = rng.random()
    for channel in distribution.channels:
        draw -= channel.probability
        if draw < 0:
            break
    else:
        meta.update(sample_outcome="absorbed", interaction="absorbed")
        return None
    loss = float(channel.energy_loss_ev)
    if loss >= energy:
        meta.update(sample_outcome="absorbed", interaction="stopped")
        return None
    meta.update(energy_loss_ev=loss, interaction=channel.key)
    azimuth = rng.uniform(0., 2. * math.pi)
    kick = channel.characteristic_angle_mrad * .001
    tx = direction[0] / direction[2] + kick * math.cos(azimuth)
    ty = direction[1] / direction[2] + kick * math.sin(azimuth)
    return x, np.array([tx]), y, np.array([ty]), clock


def _filter(state, ray):
    from temsim.energy_filter_coordinates import FILTER_TO_COLUMN_ROTATION
    from temsim.optics.energy_filter_raytrace import trace_energy_filter_batch

    batch = trace_energy_filter_batch(state, ray.x[-1] * 1e3, ray.y[-1] * 1e3,
                                      ray.tx[-1], ray.ty[-1], ray.energy_offset_ev)
    path = batch.positions_m[:batch.stop_step[0] + 1, 0] @ np.asarray(FILTER_TO_COLUMN_ROTATION).T
    path *= 1e3
    path[:, 2] += float(state.energy_filter.entrance_z_mm)
    key = str(batch.stop_key[0])
    if key == "energy_filter_output_detector" or batch.zebra_recorded[0]:
        return path, "detected", key
    if batch.reached_eels[0]:
        return path, "missed", key
    if not key:
        raise ValueError("Energy filter transport ended before a physical receiver or stop")
    return path, "intercepted", key


_LENS_LABELS = {
    "condenser_lens_1": "C1", "condenser_lens_2": "C2", "condenser_lens_3": "C3",
    "adapter_lens": "ADL", "mini_condenser": "Mini", "diffraction_lens": "DL",
    "intermediate_lens": "IL", "projector_lens_1": "P1", "projector_lens_2": "P2",
}


def _landmarks(state):
    items = [["Tip", 0.], ["Gun exit", float(state.electron_gun.exit_plane_z_mm)],
             ["OL / specimen", float(state.sample.z_mm)]]
    items.extend([_LENS_LABELS[lens.key], float(lens.z_mm)] for lens in state.lenses
                 if lens.key in _LENS_LABELS and getattr(lens, "_layout_installed", True))
    items.extend([str(a.key), float(a.z_mm)] for a in state.apertures
                 if a.enabled and getattr(a, "installed", True))
    items.extend([str(p.key), float(p.z_mm)] for p in state.recording_planes if p.inserted)
    return sorted(items, key=lambda item: item[1])


def _path(x, y, z, blocked):
    """Keep the crossing between integration rows without drawing a stopped tail."""
    xyz = np.column_stack((x[:, 0] * 1e3, y[:, 0] * 1e3, z))
    if np.isfinite(blocked):
        i = int(np.searchsorted(z, blocked))
        if z[-1] == blocked:
            return xyz
        if i < len(z) and z[i] == blocked:
            xyz = xyz[:i + 1]
        elif 0 < i < len(z):
            fraction = (blocked - z[i - 1]) / (z[i] - z[i - 1])
            end = xyz[i - 1] + fraction * (xyz[i] - xyz[i - 1])
            xyz = np.vstack((xyz[:i], end))
    if not np.isfinite(xyz).all():
        raise ValueError("Non-finite single-electron path before the first physical stop")
    return xyz


@input_io.using_state_inputs
def trace_editor(state, launch):
    """Execute one zero-current diagnostic on the worker's private instrument."""
    from temsim.column.state_layout import apply_physical_layout_to_state
    from temsim.physics.backend_execution import classical_backend_preflight
    from temsim.physics.instrument_magnetic import active_column_events
    from temsim.physics.ray_identity import emitted_source_identity
    from temsim.specimen.source import specimen_is_vacuum

    if not is_thin(state) and not (is_unified(state) and state.round_lens_field_model == "copper_coil"):
        raise ValueError("Single-electron editor transport requires Thin Lens or Ideal Coil")
    apply_physical_layout_to_state(state)
    classical_backend_preflight(state)
    if is_unified(state):
        from temsim.physics.unified_field_runtime import unified_runtime_preflight
        issues = unified_runtime_preflight(state)["issues"]
        if issues:
            raise ValueError("Ideal Coil: " + "; ".join(issues))
    z0, end = section_limits(state)
    specimen = float(state.sample.z_mm)
    vacuum = specimen_is_vacuum(state.sample)
    detectors = {str(p.key) for p in state.recording_planes if p.inserted}
    meta = dict(method="thin" if is_thin(state) else "coil",
                initial_energy_ev=float(launch["energy_ev"]), specimen_z_mm=specimen,
                landmarks=_landmarks(state), sample="vacuum" if vacuum else "atomic",
                detector="", energy_loss_ev=0., sample_reached=False,
                inserted_detectors=sorted(detectors), reused_segments=[])
    session = single_ray_segments.current()
    gun = _gun_segment(state, launch, session, meta)
    emitted = gun.exit_bundle
    history = gun.equal_time_history
    paths = [_path(history.x_m, history.y_m, history.z_mm[:, 0], gun.blocked_z_mm[0])]

    def finish(outcome, component, kinetic):
        if outcome == "detected":
            meta["detector"] = component
        meta.update(outcome=outcome, component=component, final_energy_ev=float(kinetic))
        xyz = np.vstack(paths)
        if outcome == "detected":
            from temsim.single_ray_cache import editor_clearance
            meta["clearance_mm"] = editor_clearance(state, xyz, meta)
        return xyz, meta

    if not emitted.alive[0]:
        return finish("intercepted", str(gun.blocked_key[0]), _gun_stop_energy(state, paths[0], launch))
    identity = emitted_source_identity(gun)
    events = active_column_events(state)
    initial = (emitted.x_m, emitted.tx_rad, emitted.y_m, emitted.ty_rad, emitted.flight_time_s)
    kinetic = state.electron_gun.nominal_exit_energy_ev + emitted.energy_offset_ev
    survival = (emitted.alive, gun.blocked_z_mm, gun.blocked_key)
    for incident, start, stop in ((True, z0, specimen), (False, specimen, end)):
        # The existing checkpoint proof compares the entrance phase, clock,
        # energy, grid and all consumed actions or swept field/geometry bounds.
        # Preserve the requested grid exactly when an endpoint moves.
        label = "illumination" if incident else "projection"
        previous = None
        if session is not None and session.gun_key is not None:
            previous = session.checkpoints.get(label)
            if previous is not None and (previous.plan.z_mm[0] != start or previous.plan.z_mm[-1] != stop):
                previous = None
        segment, resumed_z, resumed = _trace_segment(
            state, "incident" if incident else "000", start, stop, initial,
            kinetic - state.beam_voltage_kv * 1e3, emitted.weight, identity,
            survival, events, previous, math.inf, initial_kicks=incident,
            initial_kinetic_energy_ev=kinetic,
        )
        if session is not None and session.gun_key is not None:
            session.checkpoints[label] = segment
            if resumed and resumed_z > start:
                meta["reused_segments"].append(label)
                meta.setdefault("resume_z_mm", {})[label] = resumed_z
        ray = segment.branch
        path = _path(ray.x, ray.y, ray.z, ray.blocked_z[0])
        paths.append(path[1:])
        if not ray.alive[0]:
            component = str(ray.blocked_key[0])
            outcome = "detected" if component in detectors else "intercepted"
            # Between RK4 nodes the solver records the exact contact position
            # but only the last live energy. Keep that provenance explicit.
            energies = ray.kinetic_energy_ev[:, 0]
            valid = np.isfinite(energies)
            if not valid.any():
                raise ValueError("No kinetic energy recorded before contact")
            meta["energy_z_mm"] = float(min(path[-1, 2], ray.z[valid][-1]))
            return finish(outcome, component, np.interp(path[-1, 2], ray.z[valid], energies[valid]))
        kinetic = ray.kinetic_energy_ev[-1]
        if incident:
            meta["sample_reached"] = True
            initial = (ray.x[-1], ray.tx[-1], ray.y[-1], ray.ty[-1], ray.flight_time_s[-1])
            if not vacuum:
                initial = _scatter(state, initial, kinetic[0], launch, meta)
                if initial is None:
                    return finish(meta["sample_outcome"], "specimen", kinetic[0])
                kinetic = kinetic - meta["energy_loss_ev"]
    if state.energy_filter.enabled:
        path, outcome, component = _filter(state, ray)
        paths.append(path[1:])
        return finish(outcome, component, kinetic[0])
    return finish("missed" if detectors else "exited", "column exit", kinetic[0])
