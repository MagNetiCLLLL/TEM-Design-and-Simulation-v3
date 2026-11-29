"""Locally bisect a saved quadratic FEM mesh between the gun and C1.

Run one level at a time. The exterior and material interfaces retain the
parent facets except for conforming bisections. The new nonlinear potential is
solved on the full column, starting from the interpolated parent solution.
"""

import argparse
import math
import os
from pathlib import Path
import shutil

import psutil


def mark(mesh, gun_mm, c1_mm, gun_exit_mm=450.0):
    import numpy as np

    points = mesh.ngmesh.Coordinates()
    cells = mesh.ngmesh.Elements3D().NumPy()["nodes"]
    marks = np.zeros(mesh.ne, dtype=bool)
    for start in range(0, len(cells), 25000):
        verts = 1000 * points[cells[start : start + 25000] - 1]
        lo, hi = verts.min(axis=1), verts.max(axis=1)
        radius = np.linalg.norm(
            np.maximum(np.maximum(lo[:, :2], -hi[:, :2]), 0), axis=1
        )
        zlo, zhi = lo[:, 2] + gun_exit_mm, hi[:, 2] + gun_exit_mm
        gun = (zlo <= gun_exit_mm) & (zhi >= -30) & (radius <= 16)
        c1 = (zlo <= gun_exit_mm + 119) & (zhi >= gun_exit_mm - 20) & (radius <= 12)
        target = np.minimum(
            np.where(gun, gun_mm, np.inf), np.where(c1, c1_mm + 0.15 * radius, np.inf)
        )
        selected = np.flatnonzero(np.isfinite(target))
        sub = verts[selected]
        diameter2 = np.maximum.reduce(
            [
                np.sum((sub[:, i] - sub[:, j]) ** 2, axis=1)
                for i in range(1, 4)
                for j in range(i)
            ]
        )
        marks[start + selected] = diameter2 > target[selected] ** 2 * (1 + 1e-10)
    return marks


def material_volumes(mesh):
    import numpy as np

    coords = mesh.ngmesh.Coordinates()
    cells = mesh.ngmesh.Elements3D().NumPy()
    out = np.zeros(1 + max(cells["index"]))
    for start in range(0, len(cells), 25000):
        batch = cells[start : start + 25000]
        v = coords[batch["nodes"] - 1]
        vol = np.abs(np.linalg.det(v[:, 1:] - v[:, :1])) / 6
        out += np.bincount(batch["index"], weights=vol, minlength=len(out))
    return out


def transfer(parent_path, parent_solution, child, partial):
    import ngsolve as ng
    import numpy as np

    old = ng.Mesh(str(parent_path))
    old_u = ng.GridFunction(ng.H1(old, order=2, dirichlet="exterior"))
    old_u.Load(str(parent_solution))
    space = ng.H1(child, order=2, dirichlet="exterior")
    u = ng.GridFunction(space)
    vals = u.vec.FV().NumPy()
    v = child.ngmesh.Coordinates()
    nv = len(v)
    old_vertices = old.ngmesh.Coordinates()
    old_nv = len(old_vertices)
    old_vals = old_u.vec.FV().NumPy()
    if not np.array_equal(v[:old_nv], old_vertices):
        raise ValueError("Bisection changed an existing vertex")
    # H1 stores the vertices first, then one hierarchical coefficient per edge.
    edges = np.array([[k.nr for k in e.vertices] for e in child.edges], dtype=np.int32)
    if space.ndof != nv + len(edges):
        raise ValueError("Unexpected P2 basis ordering")
    # Coefficients on old vertices and on unsplit parent edges are identical in
    # the quadratic hierarchy. Interpolate only points actually added locally.
    old_edges = np.array(
        [[k.nr for k in e.vertices] for e in old.edges], dtype=np.int32
    )
    stride = np.int64(nv)

    def keys(e):
        return np.min(e, axis=1).astype(np.int64) * stride + np.max(e, axis=1)

    parent_keys = keys(old_edges)
    perm = np.argsort(parent_keys)
    parent_keys = parent_keys[perm]
    child_keys = keys(edges)
    loc = np.minimum(np.searchsorted(parent_keys, child_keys), len(parent_keys) - 1)
    shared = parent_keys[loc] == child_keys
    vals[nv:][shared] = old_vals[old_nv + perm[loc[shared]]]
    vals[:old_nv] = old_vals[:old_nv]
    edge_basis = ng.GridFunction(space)
    edge_basis.vec.FV().NumPy()[nv:] = 1.0
    for i in range(old_nv, nv, 20000):
        part = v[i : i + 20000]
        vals[i : i + len(part)] = old_u(old(*part.T)).ravel()
    new = np.flatnonzero(~shared)
    for i in range(0, len(new), 20000):
        ie = new[i : i + 20000]
        ids = edges[ie]
        mid = v[ids].mean(axis=1)
        pref = old_u(old(*mid.T)).ravel()
        scale = edge_basis(child(*mid.T)).ravel()
        if np.min(abs(scale)) < 0.01:
            raise ValueError("Inconsistent edge basis")
        vals[nv + ie] = (pref - vals[ids].mean(axis=1)) / scale
    vals[~np.asarray(list(space.FreeDofs()), bool)] = 0
    if not np.isfinite(vals).all():
        raise ValueError("Non-finite P2 transfer")
    u.Save(str(partial))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parent", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--gun-mm", type=float, required=True)
    parser.add_argument("--c1-mm", type=float, required=True)
    args = parser.parse_args()
    if not all(math.isfinite(h) and h > 0 for h in (args.gun_mm, args.c1_mm)):
        parser.error("Positive target lengths required")
    out, src = args.output.resolve(), args.parent.resolve()
    if out == src:
        raise ValueError("Use a separate output directory")
    proc = psutil.Process()
    proc.cpu_affinity(sorted(proc.cpu_affinity())[:8])
    os.environ["TEMSIM_NANOPROBE_FEM_OUTPUT"] = str(out)
    from common import excitation_file, inputs, read, write, sha
    import magnetic
    import ngsolve as ng
    import numpy as np

    ng.SetNumThreads(len(proc.cpu_affinity()))
    snapshot = out / "magnetic-input.json"
    if snapshot.exists() and sha(snapshot) != sha(src / snapshot.name):
        raise ValueError("Output directory contains different magnetic inputs")
    if not snapshot.exists():
        shutil.copyfile(src / snapshot.name, snapshot)
    from magnetic_coordinates import exit_from_tip_mm

    gun_exit_mm = exit_from_tip_mm(inputs()[0])
    parent_vol = src / "mesh2.vol.gz"
    parent_sol = src / "magnetic2-p2.sol"
    meta = read(src / "mesh2.json")
    parent_receipt = read(src / "magnetic2-p2.json")
    parent_sha = sha(parent_vol)
    if meta.get("mesh_format") == "netgen-local-bisection":
        expected = meta["sha256"]
    else:
        expected = read(src / "mesh2-conversion.json")["netgen"]
    if (
        parent_sha != expected
        or sha(parent_sol) != parent_receipt["solution_sha256"]
        or parent_receipt["mesh_sha256"] != meta["sha256"]
        or parent_receipt["order"] != 2
    ):
        raise ValueError("Parent magnetic archive failed identity check")
    saved_mesh = out / "mesh2.json"
    if saved_mesh.exists():
        prior = read(saved_mesh)
        if (
            prior.get("parent_mesh_sha256") != parent_sha
            or prior.get("mark_gun_mm") != args.gun_mm
            or prior.get("mark_c1_mm") != args.c1_mm
            or prior["sha256"] != sha(out / "mesh2.vol.gz")
            or prior.get("parent_solution_sha256") != parent_receipt["solution_sha256"]
        ):
            raise ValueError("Existing mesh has a different refinement or parent")
        final = out / "magnetic2-p2.json"
        if final.exists():
            receipt = read(final)
            if receipt["mesh_sha256"] != prior["sha256"] or receipt[
                "solution_sha256"
            ] != sha(out / "magnetic2-p2.sol"):
                raise ValueError("Stored result failed identity check")
            return
        if (out / "magnetic2-p2.partial.json").is_file() and (
            out / "magnetic2-p2.partial.sol"
        ).is_file():
            magnetic.solve(2, 2)
            return
    mesh = ng.Mesh(str(parent_vol))
    original = mesh.ngmesh.Coordinates().copy()
    before = material_volumes(mesh)
    history = []
    for k in range(24):
        flags = mark(mesh, args.gun_mm, args.c1_mm, gun_exit_mm)
        n = int(flags.sum())
        print("local bisection", k, "elements", mesh.ne, "marked", n, flush=True)
        if n == 0:
            break
        old_ne = mesh.ne
        mesh.SetRefinementFlags(flags)
        mesh.Refine()
        if mesh.ne <= old_ne:
            raise ValueError("Marked bisection made no progress")
        history.append([old_ne, n, mesh.ne])
    else:
        raise ValueError("Unable to attain local target")
    after = material_volumes(mesh)
    np.testing.assert_allclose(after, before, rtol=2e-10, atol=1e-17)
    vertices = mesh.ngmesh.Coordinates()
    np.testing.assert_array_equal(original, vertices[: len(original)])
    added_z = vertices[len(original) :, 2] * 1000 + gun_exit_mm
    write(
        "closure.json",
        dict(
            parent_points=len(original),
            added_points=len(added_z),
            max_initial_vertex_motion_m=0.0,
            new_point_min_z_mm=float(min(added_z)) if len(added_z) else None,
            new_point_max_z_mm=float(max(added_z)) if len(added_z) else None,
            new_points_downstream_of_600_mm=int((added_z > 600).sum()),
        ),
    )
    mesh.ngmesh.Save(str(out / "mesh2.vol.gz"))
    meta.update(
        mesh_format="netgen-local-bisection",
        sha256=sha(out / "mesh2.vol.gz"),
        parent_mesh_sha256=parent_sha,
        parent_solution_sha256=parent_receipt["solution_sha256"],
        input_sha256=sha(out / "magnetic-input.json"),
        excitation_sha256=sha(excitation_file()),
        mark_gun_mm=args.gun_mm,
        mark_c1_mm=args.c1_mm,
        refinements=history,
        nodes=mesh.nv,
        cells=mesh.ne,
        max_region_volume_difference_m3=float(np.max(abs(after - before))),
    )
    write("mesh2.json", meta)
    # Reload exactly as the native solver will, including its global edge numbering.
    del mesh
    child = ng.Mesh(str(out / "mesh2.vol.gz"))
    transfer(parent_vol, parent_sol, child, out / "magnetic2-p2.partial.sol")
    del child
    write(
        "magnetic2-p2.partial.json",
        dict(
            mesh_sha256=meta["sha256"],
            order=2,
            recipe_sha256=sha(out / "magnetic-input.json"),
        ),
    )
    magnetic.solve(2, 2)


if __name__ == "__main__":
    main()
