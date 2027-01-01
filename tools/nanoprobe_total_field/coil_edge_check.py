"""Repeat the closest camera arrivals at finer Ideal Coil integration steps.

python -m tools.nanoprobe_total_field.coil_edge_check edges.json --run RUN

RUN must include gradient.json from coil_gradient_audit --replay-all.
The saved minimum for each bore or aperture selects one source ID. Replay
their union from the captured specimen phase space with the native contact
solver. Retain the original GUI history for the first pass and every native
integration node on the two finer passes. Only selected IDs are refined.
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim import input_io
from temsim.calculation_manifest import solver_source_snapshot
from temsim.editor_batch_gun import restore_job
from temsim.editor_batch_job import _plan, _positions, _transport
from temsim.physics.instrument_magnetic import active_column_events
from temsim.physics.particle_sections import section_limits
from temsim.physics.unified_particle_contacts import compile_contact_geometry
from tools.nanoprobe_total_field.coil_gradient_audit import update_margins, verified_mesh


def selected(data, summary, gradient):
    """Recover actual source IDs, independent of the particle array order."""
    projection = gradient["active"]["projection"]
    replay = projection["replay"]
    if (any(gradient[k] != summary[k] for k in ("mesh", "request_sha256", "electrons_sha256", "illumination"))
            or gradient["projection"] != summary["mode"] or not replay["all_incident"]
            or not 0. <= replay["max_endpoint_difference_mm"] <= 1.e-6
            or not replay["replayed"] == projection["specimen"] == summary["specimen"]
            or summary["detectors"] != {"camera": projection["camera"]}):
        raise ValueError("Require a verified full projection replay of this GUI run")
    rows = replay["camera_survivor_margins"]
    margins = {r["key"]: r for r in rows}
    if (not rows or len(margins) != len(rows) or
            not all(np.isfinite([r["sampled_clearance_mm"], r["z_mm"], r["radius_mm"]]).all() for r in rows)):
        raise ValueError("Expected distinct contacts with finite recorded minima")
    ids, sample, terminal = data["source_id"], data["sample"], data["terminal_mm"]
    received = data["component"] == "camera"
    incident = np.isfinite(sample[:, 0])
    if (len(ids) != summary["count"] or len(np.unique(ids)) != len(ids)
            or received.sum() != projection["camera"] or incident.sum() != projection["specimen"]
            or (received & ~incident).any()):
        raise ValueError("Inconsistent source census")
    targets = sorted({r["id"] for r in rows})
    index = np.flatnonzero(np.isin(ids, targets))
    if (len(index) != len(targets) or not received[index].all() or
            not np.isfinite(sample[index]).all() or not np.isfinite(terminal[index]).all()):
        raise ValueError("Missing or invalid selected camera arrival")
    return ids[index], sample[index], terminal[index], margins


def trace(state, count, cohort, segments):
    ids, phase, expected, reference = cohort
    state.step_mm = .05 / segments
    if segments > 1:
        # _history_indices treats this setting as full history. It selects
        # existing RK nodes independently of the integration step above.
        state.history_step_mm = np.finfo(float).eps
    camera = state.camera
    bounds = np.linspace(state.sample.z_mm, section_limits(state)[1], segments+1)
    events = tuple(active_column_events(state))
    margins = {}
    spacing = 0.
    for start, end in zip(bounds[:-1], bounds[1:], strict=True):
        plan = _plan(state, start, end, events, count)
        phase, alive, blocked, labels, z, x, y = _transport(state, plan, phase, False)
        if segments > 1 and not np.array_equal(z, plan.z_mm):
            raise ValueError("Incomplete integration history on a refined segment")
        if end < bounds[-1]:
            if not alive.all():
                raise ValueError(f"Early stop at {state.step_mm} mm for IDs {ids[~alive].tolist()}")
        elif alive.any() or not np.all(labels == camera.key):
            raise ValueError(f"Selected trajectories missed the camera at {state.step_mm} mm")
        # A segment can omit pieces upstream or downstream of its own interval.
        # Merge by physical key, since local contact indices can differ.
        part = {}
        geometry = compile_contact_geometry(plan.unified_runtime.geometry)
        update_margins(part, geometry, z, x, y, ids, min(end, camera.z_mm))
        spacing = max(spacing, float(np.max(np.diff(z))))
        for row in part.values():
            key = row["key"]
            if key not in margins or row["sampled_clearance_mm"] < margins[key]["sampled_clearance_mm"]:
                margins[key] = row

    if margins.keys() != reference.keys():
        raise ValueError("Contact set differs from full replay")
    for key, row in margins.items():
        old = reference[key]
        if row["radius_mm"] != old["radius_mm"] or row["kind"] != old["kind"]:
            raise ValueError("Contact geometry changed")
        row["change_mm"] = row["sampled_clearance_mm"] - old["sampled_clearance_mm"]
        if segments == 1 and (abs(row["change_mm"]) > 1.e-6 or row["id"] != old["id"]
                              or abs(row["z_mm"]-old["z_mm"]) > 1.e-6):
            raise ValueError("Original-step closest approach differs from full replay")
    delta = _positions(z, x, y, blocked) - expected
    if not np.isfinite(delta).all() or np.max(abs(delta[:, 2])) > 1.e-7:
        raise ValueError("Invalid camera coordinates")
    shifts = np.linalg.norm(delta[:, :2], axis=1)
    if segments == 1 and np.max(shifts) > 1.e-6:
        raise ValueError("Original-step camera coordinates differ from GUI")
    offsets = [dict(id=int(k), dx_mm=float(d[0]), dy_mm=float(d[1]), distance_mm=float(r))
               for k, d, r in zip(ids, delta, shifts, strict=True)]
    return dict(step_mm=state.step_mm, segments=segments, max_saved_spacing_mm=spacing,
                history="all integration nodes" if segments > 1 else "GUI sampling",
                max_camera_shift_mm=float(np.max(shifts)), camera_shifts=offsets,
                camera_survivor_margins=list(margins.values()))


def audit(run):
    mesh = verified_mesh(run)
    request = json.loads((run/"job.json").read_bytes())
    summary = json.loads((run/"measurement.json").read_bytes())
    raw = (run/"gradient.json").read_bytes()
    gradient = json.loads(raw)
    context = request["context"]
    if (not summary["stationary"] or not summary["method"] == context["method"] == "coil"
            or not request["step_mm"] == summary["step_mm"] == .05
            or any(summary[k] != context[k] for k in ("illumination", "mode"))
            or request["count"] != summary["count"]):
        raise ValueError("Expected a stationary 0.05 mm Ideal Coil GUI run")
    with np.load(run/"data/electrons.npz", allow_pickle=False) as data:
        cohort = selected(data, summary, gradient)
    state = restore_job(request)
    if state.ac_deflector.scan_enabled or state.descan_deflector.scan_enabled or not state.camera.inserted:
        raise ValueError("Use stationary camera acquisition")
    with input_io.input_scope(state, inherit=False), solver_source_snapshot():
        checks = [trace(state, request["count"], cohort, n) for n in (1, 2, 4)]
    return dict(mesh=mesh, request_sha256=summary["request_sha256"], electrons_sha256=summary["electrons_sha256"],
                gradient_sha256=hashlib.sha256(raw).hexdigest(), source_ids=cohort[0].tolist(), checks=checks,
                scope="Selected camera IDs only. The two refinements use all integration nodes. "
                      "Changes are relative to the original full replay.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.run)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for row in result["checks"]:
        print(row["step_mm"], row["max_camera_shift_mm"], row["camera_survivor_margins"])


if __name__ == "__main__":
    main()
