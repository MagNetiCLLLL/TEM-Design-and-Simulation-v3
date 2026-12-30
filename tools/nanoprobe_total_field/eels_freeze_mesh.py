"""Export a new EELS mesh candidate from geometry only. Never run during an exposure."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy.interpolate import LinearNDInterpolator

from temsim.fem import eels_volume as volume


def export(path):
    points, triangles = volume._mesh(2.0, symmetric=True)
    s, ends, radius = volume._longitudinal(2.0)
    # Freeze the outer vacuum interpolation too. It used its own triangulation
    # of the physical nodes. Sample basis functions to preserve its exact weights.
    x, y = np.broadcast_arrays(np.arange(-39.0, 40.0)[:, None], np.arange(23.0)[None, :])
    basis = LinearNDInterpolator(points, np.eye(len(points)))
    element = basis.tri.find_simplex(np.stack((x, y), axis=-1))
    if np.any(element < 0):
        raise ValueError("Incomplete outer field coverage")
    vertices = basis.tri.simplices[element]
    weights = np.take_along_axis(basis(x, y), vertices, axis=2)
    sample = (points[vertices] * weights[..., None]).sum(axis=2)
    np.testing.assert_allclose(sample, np.stack((x, y), axis=-1), atol=1e-12, rtol=0.0)
    with path.open("xb") as stream:
        np.savez(
            stream,
            inputs_sha256=volume.inputs_sha256(),
            points=points,
            triangles=triangles.astype("<i8"),
            s=s,
            ends=np.asarray(ends),
            radius=radius,
            levels=12,
            vertices=vertices.astype("<i4"),
            weights=weights,
        )
    print(f"{path}  sha256={sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="New file for manual review")
    export(parser.parse_args().path)
