"""Replay recorded vacuum display histories by source ID, without emitting or counting."""
from collections.abc import Mapping

import numpy as np

from temsim.calculation_cache import state_model_signature
from temsim.gui.beam_display_source import downstream_display_branches
from temsim.gui.simulation_menu import editor_optics_mode
from temsim.gui.single_electron_panel import SingleElectronTrace
from temsim.physics.ray_identity import branch_identity
from temsim.specimen.source import specimen_is_vacuum


def _check_grid(z, start, end):
    if (np.ndim(z) != 1 or len(z) < 2 or not np.isfinite(z).all() or np.any(np.diff(z) < 0)
            or abs(z[0]-start) > 1.e-7 or abs(z[-1]-end) > 1.e-7):
        raise ValueError("Recorded path does not cover its full physical interval.")


def _trace(z, xy, source, detector, meta):
    if xy.shape != (len(z), 2) or not np.isfinite(xy).all():
        raise ValueError("Recorded path has missing positions before the receiver.")
    fields = dict(meta, source_id=int(source), detector=detector, component=detector,
                  outcome="detected", sample="vacuum", sample_reached=True,
                  cache_kind="recorded", preview_only=True, detector_z_mm=float(z[-1]))
    return SingleElectronTrace(xy[:, 0], xy[:, 1], z, fields, {})


def _fem(window):
    from temsim.fem.profiles import load_profile
    from temsim.fem.single_receiver import _markers

    # The active page has already verified the projection file digest, census
    # and per-source endpoints. Never look up a result by directory or recency.
    context = window._single_electron_context()
    page = window.fem_page
    incident = page.ray_paths
    if incident is None or not page.projection or page._preview is not None:
        raise ValueError("Wait for the complete FEM column calculation before replay.")
    if context["specimen"]["specimen"] != "vacuum" or np.any(context.get("scan_nm", (0., 0.))):
        raise ValueError("These FEM paths were recorded in vacuum at zero scan displacement.")
    report = page.result
    data, post = page.projection
    geometry = data["geometry"]
    detector = geometry["detector"]
    if context["receiver"] != detector:
        raise ValueError("Select the recorded projector receiver or trace an electron to the new readout.")
    if (data.get("preview_only") or data["calibration"]["mode"] != context["mode"]
            or data["path_sha256"] != context["projection_sha256"]
            or data["incident_sha256"] != context["field_sha256"]
            or report["field_sha256"] != context["field_sha256"]
            or data.get("illumination_mode", "nano_probe") != context["illumination"]
            or (report.get("illumination") and not report.get("landings_sha256"))
            or data.get("incident_landings_sha256") != report.get("landings_sha256")):
        raise ValueError("The recorded projection and current illumination no longer match. Retrace the column.")
    sample = geometry["sample_z_mm"]
    _check_grid(incident.z_mm, 0., sample)
    _check_grid(post.z_mm, sample, geometry["detector_z_mm"])
    for segment in (incident, post):
        ids = segment.source_ids
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
                or len(np.unique(ids)) != len(ids) or segment.groups.shape != ids.shape
                or segment.xy_mm.shape != (len(ids), len(segment.z_mm), 2)):
            raise ValueError("Missing or ambiguous source IDs in the recorded FEM paths.")
    meta = {k: context[k] for k in ("method", "mode", "illumination", "field_sha256")}
    meta.update(specimen_z_mm=sample,
                landmarks=_markers(load_profile(context["profile"]), report, data, detector))
    z = np.r_[incident.z_mm[:-1], post.z_mm]
    rows = {int(key): i for i, key in enumerate(incident.source_ids) if incident.groups[i] == 3}
    traces = {}
    for j in np.flatnonzero(post.groups == 4):
        source = int(post.source_ids[j])
        if source not in rows:
            raise ValueError("Missing illumination history for a projected electron.")
        before, after = incident.xy_mm[rows[source]], post.xy_mm[j]
        if not np.allclose(before[-1], after[0], atol=1.e-8, rtol=1.e-6):
            raise ValueError("FEM histories do not meet at the specimen.")
        traces[source] = _trace(z, np.vstack((before[:-1], after)), source, detector, meta)
    return traces


def _positions(branch, index):
    return np.column_stack((branch.x[:, index], branch.y[:, index])) * 1000.


def _gun_prefix(gun, row, first_z):
    from temsim.optics.electron_gun.base import native_history_for_ray

    history, k = native_history_for_ray(gun, row)
    if history is None:
        if first_z > 1.e-7:
            raise ValueError("The native gun history was not retained. Recalculate the full column.")
        return np.empty(0), np.empty((0, 2))
    z = history.z_mm[:, k]
    crossing = np.flatnonzero(z >= first_z-1.e-10)
    if not len(crossing) or z[0] > 1.e-7:
        raise ValueError("The recorded source does not reach the incident path.")
    stop = crossing[0]
    prefix = z[:stop]
    if not np.isfinite(prefix).all() or np.any(np.diff(prefix) < 0):
        raise ValueError("Missing or non-forward gun history.")
    return prefix, np.column_stack((history.x_m[:stop, k], history.y_m[:stop, k])) * 1000.


class _EditorPaths(Mapping):
    """Do not materialize all possible full-resolution trajectories in the GUI."""

    def __init__(self, gun, front, back, meta):
        self.gun, self.front, self.back, self.meta = gun, front, back, meta
        self.rows = {}

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, source):
        g, i, j = self.rows[source]
        a, b = self.front, self.back
        gun_z, gun_xy = _gun_prefix(self.gun, g, a.z[0])
        front = _positions(a, i)
        back = _positions(b, j)
        if not np.allclose(front[-1], back[0], atol=1.e-8, rtol=1.e-6):
            raise ValueError("This electron's recorded histories do not meet at the specimen.")
        # Clip any computational tail at the first physical detector hit,
        # using the column diagram's linear intersection between saved nodes.
        stop = float(b.blocked_z[j])
        k = np.searchsorted(b.z, stop, side="left")
        if not 0 < k < len(b.z):
            raise ValueError("Recorded detector hit falls outside the available path.")
        end = [np.interp(stop, b.z, col) for col in back.T]
        z = np.r_[gun_z, a.z, b.z[1:k], stop]
        xy = np.vstack((gun_xy, front, back[1:k], end))
        return _trace(z, xy, source, b.blocked_key[j], self.meta)


def _editor(window):
    from temsim.editor_single_ray import _landmarks

    result = window.workspace._last_result
    if result is None or window.workspace._ray_extent_stale:
        raise ValueError("Calculate Column Rays with the current editor settings before replay.")
    method = editor_optics_mode(window.state)
    state = result.state_snapshot
    if (method is None or editor_optics_mode(state) != method
            or result.model_signature != state_model_signature(window.state)):
        raise ValueError("The retained result belongs to different instrument settings. Update Column Rays.")
    if not specimen_is_vacuum(state.sample) or state.energy_filter.enabled:
        raise ValueError("Editor replay requires a recorded vacuum path without an energy filter.")
    sim = result.simulation
    gun, front = sim.gun_trace, sim.incident
    branches, _ = downstream_display_branches(result)
    if gun is None or front is None or len(branches) != 1:
        raise ValueError("Replay requires one complete vacuum branch and a recorded gun.")
    back, = branches
    sample = float(state.sample.z_mm)
    if front.z[0] > state.electron_gun.exit_plane_z_mm + 1.e-7:
        raise ValueError("This partial result lacks the beginning of the column.")
    _check_grid(front.z, front.z[0], sample)
    _check_grid(back.z, sample, back.z[-1])
    illumination, mode = window._state_operating_mode_keys(window.state)
    paths = _EditorPaths(gun, front, back, dict(method=method, illumination=illumination, mode=mode,
                                                specimen_z_mm=sample, landmarks=_landmarks(state)))
    receivers = {p.key: p.z_mm for p in state.recording_planes if p.inserted}
    source, incident, projected = (np.asarray(gun.exit_bundle.ray_id), branch_identity(front, sim)[0],
                                    branch_identity(back, sim)[0])
    for ids in (source, incident, projected):
        if (ids.ndim != 1 or ids.dtype.kind not in "iu" or np.any(ids < 0)
                or len(np.unique(ids)) != len(ids)):
            raise ValueError("The vacuum history lacks unique source IDs. Recalculate the full column.")
    # ID order can differ in the gun, incident branch and compacted exits.
    common, g, i = np.intersect1d(source, incident, assume_unique=True, return_indices=True)
    matched, index, j = np.intersect1d(common, projected, assume_unique=True, return_indices=True)
    hit = (np.asarray(gun.exit_bundle.alive)[g[index]] & np.asarray(front.alive)[i[index]]
           & np.isfinite(back.blocked_z[j]))
    for key, a, b, c in zip(matched[hit], g[index][hit], i[index][hit], j[hit]):
        plane = receivers.get(back.blocked_key[c])
        if plane is not None and abs(plane-back.blocked_z[c]) < 1.e-7 and plane <= back.z[-1]+1.e-7:
            paths.rows[int(key)] = (a, b, c)
    return paths


def recorded_paths(window):
    """Return the current complete detector arrivals, keyed by recorded source ID."""
    try:
        paths = _fem(window) if window._material_fields_active else _editor(window)
    except (AttributeError, IndexError, KeyError, TypeError, OSError) as exc:
        raise ValueError("The current result lacks verified full-column histories. Update Column Rays.") from exc
    if not paths:
        raise ValueError("No recorded path connects the tip to an inserted detector in this result.")
    return paths
