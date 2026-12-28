"""Resolve rapid objective variation while keeping the original physical stop and observation planes."""
from __future__ import annotations

import numpy as np


START_M = 1.592


def _substeps(spec):
    n = 1 if spec is None else spec.get("rk_substeps", 1)
    if type(n) is not int or n < 1:
        raise ValueError("Objective RK substeps must be a positive integer")
    return n


def refined_z(z, spec):
    """Subdivide intervals ending at or beyond START_M, including the one crossing it."""
    n = _substeps(spec)
    if n == 1:
        return z
    base = np.asarray(z, dtype=float)
    if base.ndim != 1 or len(base) < 2 or not np.isfinite(base).all() or np.any(np.diff(base) <= 0):
        raise ValueError("Expected increasing column knots in metres")
    first = np.searchsorted(base[1:], START_M)
    if first == len(base)-1:
        return z
    tail = np.linspace(base[first:-1], base[first+1:], n, endpoint=False, axis=-1)
    tail[:, 0] = base[first:-1]
    result = np.r_[base[:first], tail.ravel(), base[-1]]
    if np.any(np.diff(result) <= 0):
        raise ValueError("Objective substeps are too small to resolve")
    return result


def refine_mesh(mesh, spec):
    """Return a column mesh with new RK4 nodes, retaining any existing aperture restrictions.

    The population trace also passes its prepared mesh to the chromatic pencil.
    Record the refinement to avoid subdividing a second time in that path.
    """
    n = _substeps(spec)
    if n == 1 or mesh.get("objective_rk_substeps") == n:
        return mesh
    if "objective_rk_substeps" in mesh:
        raise ValueError("Choose a different objective step size on the original column mesh")
    base = mesh["z"]
    z = refined_z(base, spec)
    if z is base:
        return mesh
    indices = np.searchsorted(z, base)
    nodes = np.empty(2*len(z)-1)
    nodes[::2], nodes[1::2] = z, .5*(z[:-1]+z[1:])
    ez = mesh["electric_z"]
    j = np.searchsorted(ez, nodes, side="right")-1
    if j[0] < 0 or j[-1] >= len(ez)-1:
        raise ValueError("The electrostatic solution must enclose the refined column")
    dz = ez[j+1]-ez[j]
    return dict(mesh, z=z, radius=np.repeat(mesh["radius"], np.diff(indices)),
                observations=indices[mesh["observations"]], objective_base_z=base,
                objective_rk_substeps=n, electric_index=j, electric_dz=dz,
                electric_fraction=(nodes-ez[j])/dz)
