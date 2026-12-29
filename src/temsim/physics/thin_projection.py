"""Post-specimen ray transport through the installed thin column and receivers."""
from __future__ import annotations

from copy import copy

import numpy as np

from temsim.physics.column_wall import clip_column_wall
from temsim.physics.instrument_magnetic import active_column_events, events_overlapping_interval
from temsim.physics.particle_sections import section_limits
from temsim.physics.recording_clipping import clip_recording_planes
from temsim.physics.thin_optics import build_thin_plan, execute_thin_plan
from temsim.simulation_modes import is_thin


def trace_postspecimen(state, x_m, y_m, tx_rad, ty_rad, energy_offset_ev=0., *, start_z_mm=None):
    """Trace flat or gridded exit phase space. Each electron can be recorded once.

    Slopes are dx/dz and dy/dz. Empty stop keys denote free exit. Drifts between
    thin elements are exact, so retain physical edges and receiver nodes only.
    """
    if not is_thin(state):
        raise ValueError("Post-specimen thin transport requires the thin lens method")
    if state.vacuum_map.enabled:
        raise ValueError("Thin optical transport requires vacuum")
    start = float(state.sample.z_mm if start_z_mm is None else start_z_mm)
    end = float(section_limits(state)[1])
    if not float(state.sample.z_mm) <= start < end:
        raise ValueError("Exit plane must be between the specimen and the end of the column")
    column = copy(state)
    column.history_step_mm = end - start
    receivers = tuple(float(p.z_mm) for p in column.recording_planes if p.inserted)
    events = events_overlapping_interval(column, active_column_events(column), start, end)
    plan = build_thin_plan(column, start, end, events, save_z_mm=receivers)
    arrays = np.broadcast_arrays(*(np.asarray(a, float) for a in (x_m, tx_rad, y_m, ty_rad, energy_offset_ev)))
    shape = arrays[0].shape
    flat = [a.ravel() for a in arrays]
    n = flat[0].size
    hits = np.full(n, "", dtype="U96")
    z_mm, x_mm, y_mm = (np.empty(n) for _ in range(3))
    for first in range(0, n, 8192):
        ix = slice(first, first + 8192)
        z, x, _, y, _, _ = execute_thin_plan(column, plan, *(a[ix] for a in flat),
                                             include_initial_plane_kicks=False)
        count = x.shape[1]
        stops = clip_recording_planes(column, z, x, y, np.ones(count, bool),
                                      np.full(count, np.nan), [""] * count)
        alive, blocked, keys = clip_column_wall(column, z, x, y, *stops)
        target = np.where(alive, end, blocked)
        hits[ix] = keys
        z_mm[ix] = target
        right = np.searchsorted(z, target).clip(1, len(z)-1)
        left = right - 1
        fraction = (target - z[left]) / (z[right] - z[left])
        rays = np.arange(count)
        for values, dest in ((x, x_mm), (y, y_mm)):
            dest[ix] = 1.e3 * ((1. - fraction) * values[left, rays] + fraction * values[right, rays])
    return {key: values.reshape(shape) for key, values in
            (("key", hits), ("z_mm", z_mm), ("x_mm", x_mm), ("y_mm", y_mm))}
