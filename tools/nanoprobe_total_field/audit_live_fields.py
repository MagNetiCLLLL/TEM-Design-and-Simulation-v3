"""Audit signed-field interpolation against independent numerical trajectories."""

from __future__ import annotations

import numpy as np


def _compare(response, names, offset):
    from temsim.physics.fem_inner_batch import _batch, _REPLAY

    session = response.session
    up, down = response.up.copy(), response.down.copy()
    for name in names:
        value = response.values[name]
        left, right = response._setting(name, value + offset*max(.01*abs(value), .001))
        up.update({k: v for k, v in left.items() if v != response.up[k]})
        down.update({k: v for k, v in right.items() if v != response.down[k]})
    preview = response.lookup(up, down)
    if preview is None or not response.field_trace:
        raise ValueError(f"Missing signed-field response for {names} at {offset}")
    c = session.bundle
    c.prepare_field(up)
    end, loss, paths = _batch(c.initial, c.energies, c.mesh["z"], c.aperture2, c.obs,
                              c.r[1], c.factor, c.inner, c.vector)
    ok = loss == -1
    np.testing.assert_array_equal(session.ids, preview["source_ids"])
    np.testing.assert_array_equal(np.isfinite(preview["upstream"][:, -1, 0]), ok)
    np.testing.assert_array_equal(preview.get("pending", np.zeros_like(ok)), loss == _REPLAY)
    column = preview["upstream"][:, -len(c.obs):]
    np.testing.assert_array_equal(np.isfinite(paths), np.isfinite(column))
    column_nm = float(np.nanmax(np.abs(paths*1000. - column)))*1e6
    hits = np.zeros_like(ok)
    sample_pm = relay_nm = screen_nm = None
    if ok.any():
        states = end[ok].copy()
        states[:, :2] *= 1000.
        session.relay.update(down)
        direct = session.base.trace(states, c.energies[ok], keep=len(states))
        hits[ok] = direct.hit
        predicted = preview["xy_mm"][ok]
        np.testing.assert_array_equal(direct.z_mm, preview["z_mm"])
        np.testing.assert_array_equal(np.isfinite(direct.xy_mm), np.isfinite(predicted))
        delta = np.abs(direct.xy_mm - predicted)
        sample_pm = float(np.max(np.abs(end[ok, :2] - preview["exit_state"][ok, :2])))*1e12
        relay_nm = float(np.nanmax(delta))*1e6
        if hits.any():
            screen_nm = float(np.nanmax(delta[direct.hit, -1]))*1e6
    np.testing.assert_array_equal(hits, preview["hit"])
    if column_nm > 50. or (ok.any() and (sample_pm > .5 or relay_nm > 50.)):
        raise ValueError(f"Live path tolerance exceeded for {names} at {offset}")
    return [names, offset, int(ok.sum()), int((loss == _REPLAY).sum()), int(hits.sum()),
            column_nm, sample_pm, relay_nm, screen_nm]


def audit(source, incident, projection, mode):
    from concurrent.futures import ThreadPoolExecutor
    from temsim.fem.profiles import default_fem_profile
    from temsim.fem.resources import limit_worker
    from tools.nanoprobe_total_field.live_paths import LivePaths, _display_threads, _early_projection
    from tools.nanoprobe_total_field.live_response import LiveResponse

    cpus, _ = limit_worker(wait_for_capacity=True, preview=True)
    _display_threads(len(cpus))
    with ThreadPoolExecutor(1) as stage:
        session = LivePaths(default_fem_profile(), incident, projection, source/"gun", source/"relay",
                            None, stage=stage)
        if len(session.ids) != 64 or session.plan["count"] != 100_000:
            raise ValueError("Expected the default 100,000-electron reference with 64 matched IDs")
        rows = np.linspace(0, 63, 16, dtype=int)
        response = _early_projection(session, rows, source/"released")
    session.prepare_column()
    session.select_display(rows)
    session.allow_partial_preview = True
    if response is None:
        response = LiveResponse(session, session.reference)
        response.enable_fields()
    else:
        response.attach_verified_column(session)
    drives = ["C1", "C2", "C3", "Mini", "OL"]
    if mode == "nanoprobe":
        drives.extend(["ADL", "TL22", "TL21", "TL12", *response.trims])
    drives.extend(name for name in response.down if name != "OL")
    if (len(drives) != (34 if mode == "nanoprobe" else 22)
            or not response.prepare(drives, lambda: False)
            or response.fields is None or set(drives) != response.fields.valid):
        raise ValueError("Not all field checks passed")
    groups = [[k] for k in drives] + [
        ["C1", "C2"], ["C1", "C2", "C3", "Mini", "OL"],
        ["C1", "C2", "C3", "OL", "Image TL11", "P2"], ["DL", "IL", "P1", "P2"], drives]
    return [_compare(response, names, offset)
            for names in groups for offset in (.37, -.5, 10.44, -14.94, 22.44, 24.84)]
