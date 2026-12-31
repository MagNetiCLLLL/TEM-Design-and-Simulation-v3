"""One private, immutable launch from the active GUI column to its receiver."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def request_bytes(context, launch):
    return json.dumps({"context": context, "launch": launch}, sort_keys=True, allow_nan=False).encode("utf8")


def trace(context, launch):
    method = context["method"]
    if method == "hard_edge_lens_fem":
        from temsim.fem.single_receiver import trace_fem

        return trace_fem(context, launch)
    if method not in ("thin", "coil"):
        raise ValueError("Select Thin Lens, Ideal Coil or Hard-Edge Lens FEM")
    from temsim.instrument_snapshot import InstrumentSnapshot
    from temsim.editor_single_ray import trace_editor

    state = InstrumentSnapshot.from_dict(context["state"]).restore()
    expected = "ideal_thin" if method == "thin" else "unified"
    if state.simulation_mode != expected or (method == "coil" and state.round_lens_field_model != "copper_coil"):
        raise ValueError("The lens solver does not own these instrument settings")
    return trace_editor(state, launch)


def run(request, output):
    raw = request.read_bytes()
    job = json.loads(raw)
    context, launch = job["context"], job["launch"]
    from temsim.physics.transport_progress import transport_progress

    with transport_progress(lambda detail: print("Single ray |", detail, flush=True)):
        points, info = trace(context, launch)
    xyz = np.asarray(points, dtype=np.float64)
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not len(xyz) or not np.isfinite(xyz).all():
        raise ValueError("Invalid single-electron path")
    for key in ("mode", "illumination"):
        info.setdefault(key, context[key])
        if info[key] != context[key]:
            raise ValueError(f"Single-electron {key} changed during tracing")
    info.update(method=context["method"], emission=launch, request_sha256=hashlib.sha256(raw).hexdigest())
    np.savez_compressed(output, x_mm=xyz[:, 0], y_mm=xyz[:, 1], z_mm=xyz[:, 2],
                        metadata_json=json.dumps(info, allow_nan=False))


def serve(request, output, *, stream=None):
    """One job at a time. Files keep binary trajectories out of the Qt message loop."""
    import sys
    from temsim.single_ray_segments import segment_session

    stream = sys.stdin if stream is None else stream
    with segment_session():
        while True:
            try:
                run(request, output)
                response = {"ok": True}
            except Exception as exc:
                # Fail the current launch only. Never reuse an output from another job.
                response = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
            print("TEM_RAY_READY " + json.dumps(response, ensure_ascii=True), flush=True)
            line = stream.readline()
            if not line:
                return
            job = json.loads(line)
            request, output = Path(job["request"]), Path(job["output"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--serve", action="store_true", help="Keep the validated segment cache between requests")
    args = parser.parse_args()
    if args.serve:
        serve(args.request, args.output)
    else:
        run(args.request, args.output)
