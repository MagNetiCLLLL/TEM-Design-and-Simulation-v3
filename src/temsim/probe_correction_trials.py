"""Adapters for fixed FEM landings and physical controls of the editable instrument."""
import json
from pathlib import Path

import numpy as np

from temsim.instrument_snapshot import capture_instrument_snapshot
from temsim.optics.corrector_channels import (
    ControlSpec, _control_values, _set_controls, channel_control_specs,
)
from temsim.optics.probe_correction import ProbeFrame
from temsim.paths import project_root


def saved_hpc_run():
    return project_root() / "configs/operating_modes/hpc_pupil"


def read_fem_frame(folder):
    folder = Path(folder)
    profile = json.loads((folder / "profile.json").read_text(encoding="utf-8"))
    result = json.loads((folder / "result.json").read_text(encoding="utf-8"))
    if (profile["solution_sha256"] != result["field_sha256"] or profile["source_count"] != result["emitted"]
            or result["currents_A"] != profile["excitation_A"]):
        raise ValueError("The result and the magnetic working point do not match")
    with np.load(folder / "trajectories.npz", allow_pickle=False) as data:
        ids, displayed = data["sample_ids"], data["selected_ids"]
        # Spread display lines over transmitted source IDs, independently of the fit population.
        rows = np.flatnonzero(np.isin(displayed, ids))
        rows = rows[np.linspace(0, len(rows)-1, min(48, len(rows)), dtype=int)]
        weights = data["emitter_weights_uA"]
        if (len(weights) != result["emitted"] or np.count_nonzero(weights > 0) < 1000
                or np.any(ids < 0) or np.any(ids >= len(weights))
                or len(ids) != result["sample"] or not np.array_equal(weights[ids], data["sample_weights_uA"])):
            raise ValueError("Stored specimen particles do not match the emitted population")
        frame = ProbeFrame(data["z_mm"], data["paths_mm"][rows], ids,
                           weights[ids]*1000, data["sample_xy_um"]*1000, data["sample_slopes"]).validate()
    if (not np.isclose(frame.current_na.sum(), result["sample_nA"], rtol=1e-9)
            or abs(frame.z_mm[-1] - result["specimen_z_mm"]) > 1e-8):
        raise ValueError("Specimen current or plane disagrees with the saved trace")
    return frame, dict(model="Geometrical pupil perturbation of fixed FEM landings",
                       working_point=profile["name"], field_sha256=result["field_sha256"],
                       emitted=result["emitted"], source_folder=str(folder))


PHYSICAL_TERMS = ("C1", "A1", "A2")


def _approximation(state):
    if state.simulation_mode == "ideal_thin":
        return "thin"
    if state.simulation_mode == "unified" and state.round_lens_field_model == "copper_coil":
        return "coil"
    return None


def _trial_controls(state, term):
    if term is None:
        return ()
    mode = _approximation(state)
    if term == "C1":
        objective = next(lens for lens in state.lenses if lens.key == "objective_lens")
        if not objective.enabled:
            raise ValueError("Objective defocus requires an enabled objective")
        if not mode:
            return (ControlSpec(objective.key, "percent", "%", 0., objective.max_percent, .001),)
        field, unit, step = ("field_t", "T", 1e-5) if mode == "thin" else ("current_a", "A", .001)
        return (ControlSpec(objective.key, field, unit, -np.inf, np.inf, step),)
    if not mode:
        return channel_control_specs(state, "probe", term.lower() + "_fine")
    station = {"A1": "probe_qpol_quadrupole", "A2": "probe_hpol_hexapole"}[term]
    from temsim.editable_auxiliary import auxiliary_channels
    if station not in auxiliary_channels(state):
        raise ValueError(f"{term} requires the installed, enabled {station} station")
    unit, step = ("T·mm", 1e-6) if mode == "thin" else ("A", .001)
    return tuple(ControlSpec(station, axis, unit, -np.inf, np.inf, step) for axis in ("x", "y"))


def _drive_values(state, specs):
    if not specs or not _approximation(state):
        return _control_values(state, specs)
    from temsim.editable_auxiliary import auxiliary_controls
    from temsim.editable_optics import lens_controls
    control = lens_controls if specs[0].key == "objective_lens" else auxiliary_controls
    row = control(state, specs[0].key)
    return np.array([row[s.field] for s in specs])


def _write_drives(state, specs, values):
    if not len(specs):
        return
    if len(specs) != len(values) or not np.isfinite(values).all():
        raise ValueError("Invalid signed control vector")
    if not _approximation(state):
        _set_controls(state, specs, values)
        return
    from temsim.editable_auxiliary import set_auxiliary_strength
    from temsim.editable_optics import set_thin_lens, set_coil_current
    if specs[0].field == "field_t":
        set_thin_lens(state, specs[0].key, field_t=values[0])
    elif specs[0].field == "current_a":
        set_coil_current(state, specs[0].key, values[0])
    else:
        set_auxiliary_strength(state, specs[0].key, x=values[0], y=values[1])


class WindingTrials:
    """Retrace signed drive perturbations from a detached, fixed instrument and source."""
    linear = False

    def __init__(self, snapshot, target, multiplier, cancelled):
        if target is not None and target not in PHYSICAL_TERMS:
            raise ValueError("No independent electrical correction route for this term")
        self.snapshot, self.cancelled = snapshot, cancelled
        state = snapshot.restore()
        if state.electron_gun.emitter.ray_count < 1000:
            raise ValueError("Choose at least 1,000 original positive-current Tip particles")
        self.specs = _trial_controls(state, target)
        self.labels = [f"{s.key}.{s.field} ({s.unit})" for s in self.specs]
        self.base = _drive_values(state, self.specs)
        self.steps = np.array([s.step * multiplier for s in self.specs])
        self.seed = None
        self._observed = None

    def observe(self, offsets):
        from temsim.simulation_pipeline import calculate_particle_section

        self._observed = None
        state = self.snapshot.restore()
        if np.any(offsets):
            _write_drives(state, self.specs, self.base + offsets*self.steps)
        state._tuning_cancelled = self.cancelled
        surface = state.sample.upper_surface_z_mm
        # The production section checks upstream signatures before reusing the baseline.
        result = calculate_particle_section(state, target_z_mm=surface,
            component_keys=tuple(dict.fromkeys(s.key for s in self.specs)),
            existing_result=self.seed, acquire_stem=False)
        if self.seed is None:
            self.seed = result
        if self.specs:
            self._observed = state, result.simulation.incident
        return specimen_frame(result, state)

    def relative_crossovers(self):
        from temsim.optics.relative_crossovers import branch_relative_crossover_report
        return branch_relative_crossover_report(*self._observed)


def specimen_frame(result, state):
    from temsim.physics.beam_current import effective_source_current_a
    from temsim.physics.beam_statistics import original_source_population

    sim = result.simulation
    original_source_population(sim.gun_trace)
    branch = sim.incident
    cp = sim.section_checkpoint.segments[0].checkpoints
    surface = state.sample.upper_surface_z_mm
    if abs(cp.z_mm[-1]-surface) > 1e-8 or abs(branch.z[-1]-surface) > 1e-8:
        raise ValueError("Missing exact specimen upper-surface checkpoint")
    take = np.flatnonzero(branch.alive & (branch.ray_weight > 0))
    take = take[np.argsort(branch.source_ray_id[take])]
    display = take[np.linspace(0, len(take)-1, min(48, len(take)), dtype=int)]
    paths = np.stack((branch.x[:, display].T, branch.y[:, display].T), axis=2)*1000
    return ProbeFrame(np.asarray(branch.z), paths, branch.source_ray_id[take],
        branch.ray_weight[take]*effective_source_current_a(state)*1e9,
        np.column_stack((cp.x_m[-1, take], cp.y_m[-1, take]))*1e9,
        np.column_stack((cp.tx_rad[-1, take], cp.ty_rad[-1, take]))).validate()


def apply_drives(state, snapshot, specs, values):
    """Validate detached, then commit only the measured controls; roll back on failure."""
    if capture_instrument_snapshot(state).physical_digest != snapshot.physical_digest:
        raise ValueError("Instrument changed since measurement. Repeat the perturbations.")
    detached = snapshot.restore()
    if np.array_equal(_drive_values(state, specs), values):
        return
    _write_drives(detached, specs, values)
    expected = capture_instrument_snapshot(detached).physical_digest
    previous = _drive_values(state, specs)
    try:
        _write_drives(state, specs, values)
        if capture_instrument_snapshot(state).physical_digest != expected:
            raise ValueError("Applied drives differ from the verified specimen trial")
    except Exception:
        if _approximation(state):
            original = snapshot.restore()
            state.thin_lens_planes = original.thin_lens_planes
            state.ideal_coil_inputs = original.ideal_coil_inputs
            from temsim.editable_optics import _reset_caches
            _reset_caches(state)
        else:
            _set_controls(state, specs, previous)
        raise
