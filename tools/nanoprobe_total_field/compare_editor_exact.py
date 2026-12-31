"""Compare two full exact-launch captures on the union of their axial coordinates."""
import argparse
import json
from pathlib import Path

import numpy as np


def _read(file):
    with np.load(file, allow_pickle=False) as data:
        points = data["points"]
        meta = json.loads(str(data["metadata"]))
        elapsed = float(data["ms"])
    if (points.ndim != 2 or points.shape[1] != 3 or len(points) < 2
            or not np.isfinite(points).all() or np.any(np.diff(points[:, 2]) <= 0.)
            or not np.isfinite(elapsed) or elapsed <= 0 or meta["reused_segments"]):
        raise ValueError("Expected a fresh, finite, forward exact trajectory")
    return points, meta, elapsed


def compare(reference, trial):
    p, a, old = _read(reference)
    q, b, new = _read(trial)
    for key in ("emission", "method", "illumination", "mode", "sample", "specimen_z_mm",
                "landmarks", "inserted_detectors", "component", "outcome"):
        if a[key] != b[key]:
            raise ValueError(f"Mismatch in {key}")
    if not np.array_equal(p[[0, -1], 2], q[[0, -1], 2]):
        raise ValueError("Trajectories span different axial intervals")

    def distance(z):
        return 1.e6 * np.hypot(*(
            np.interp(z, p[:, 2], p[:, i]) - np.interp(z, q[:, 2], q[:, i]) for i in (0, 1)
        ))

    nodes = np.union1d(p[:, 2], q[:, 2])
    delta = distance(nodes)
    planes = {name: float(distance(z)) for name, z in a["landmarks"]
              if p[0, 2] <= z <= p[-1, 2]}
    return dict(emission=a["emission"], component=a["component"],
                before_ms=old, after_ms=new, speedup=old/new, rows=[len(p), len(q)],
                maximum_xy_nm=float(delta.max()), at_z_mm=float(nodes[delta.argmax()]),
                specimen_xy_nm=float(distance(a["specimen_z_mm"])) if a["sample_reached"] else None,
                terminal_xy_nm=float(delta[-1]), plane_xy_nm=planes,
                terminal_energy_difference_ev=abs(a["final_energy_ev"]-b["final_energy_ev"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("trial", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.reference, args.trial), indent=2, allow_nan=False))
