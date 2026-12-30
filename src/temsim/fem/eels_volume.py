"""Global magnetostatic T/Omega solve for the entire post-column spectrometer.

Linear triangular prisms in the moving (outward x, y, s) frame. The physical
axial metric in the 90 degree sector is 1+x/R. The one reflection used is
the exact horizontal median plane. All stages share the same 3-D air and
iron domain, including straight overhangs outside the sector. The loads
are closed bulk windings expressed as curl(T). Solve for mm, A and T.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import tomllib

import numpy as np
from matplotlib.path import Path as Polygon
from scipy.constants import mu_0
from scipy.linalg import cholesky, solve_triangular
from scipy.spatial import Delaunay
from scipy.sparse import coo_matrix
from threadpoolctl import threadpool_limits

from temsim.paths import project_root
from . import eels_mesh
from .eels_magnets import inputs_sha256, sections
from .eels_transport import layout, parts


LEGACY = "joint-eels-prism-v1"
VERSION = "joint-eels-prism-v2"
# Match the BLAS reduction order used to calibrate both fixed-current profiles.
# Small eigenvector differences are magnified by the 1600 µm/eV relay.
PROFILE_THREADS = eels_mesh.FIXED_METADATA["blas_threads"]
# Dipole and sextupole trims share the carrier windings. Order 1, 2, 3
# all have odd scalar potential in y for the sine excitation pattern.
DRIVES = ["prism"] + [f"{prefix}{i:02d}" for prefix in ("Q", "D", "S") for i in range(1, 11)]


def recipe():
    return tomllib.loads((project_root() / "configs/physics/eels_magnets.toml").read_text(encoding="utf8"))


def _unique(a):
    return np.unique(np.round(a, 7), axis=0)


def _cross(u, v):
    return u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]


def _mesh(scale, *, symmetric=False):
    """Conforming Delaunay triangulation of the overlay of both magnet sections."""
    radius = parts()["tapered_prism"]["prism_radius_mm"]
    border = radius * 0.92
    lines = []
    params = recipe()
    for y in params["prism"]["coil_y_mm"]:
        w = params["prism"]["coil_x_mm"][0]
        lines.append([[-w, y], [w, y]])
    for k in range(7):
        t = k * np.pi / 6
        n = np.array([-np.cos(t), np.sin(t)])
        for r in params["m12"]["coil_x_mm"]:
            side = np.array([n[1], -n[0]]) * params["m12"]["coil_y_mm"][0]
            edge = r * n + np.array([-side, side])
            edge[:, 1] = np.maximum(0.0, edge[:, 1])
            lines.append(edge)
    for kind in ("prism", "quad"):
        for body in sections(kind):
            x = body.xy_mm * ([1.0, 1.0] if kind == "prism" else [-1.0, 1.0])
            if np.max(x[:, 1]) <= 1.0e-6:
                continue
            for a, b in zip(x, np.roll(x, 1, axis=0)):
                if max(a[1], b[1]) < -1.0e-6:
                    continue
                if min(a[1], b[1]) < -1.0e-6:
                    q = a - a[1] / (b[1] - a[1]) * (b - a)
                    a, b = (q, b) if a[1] < 0.0 else (a, q)
                if np.linalg.norm(a - b) > 1.0e-6:
                    lines.append([a, b])
    lines += [
        [[-border, 0.0], [border, 0.0]],
        [[-border, 0.0], [-border, border]],
        [[border, 0.0], [border, border]],
        [[-border, border], [border, border]],
    ]
    if symmetric:
        # Fit the union of both outlines, including the small physical taper.
        # Mirror the triangulation, never the materials or the current sources.
        lines += [np.asarray(line) * [-1.0, 1.0] for line in lines]
        lines.append([[0.0, 0.0], [0.0, border]])
    lines = _unique(np.asarray([sorted(np.asarray(line).tolist()) for line in lines]))
    a, b = lines[:, 0], lines[:, 1]
    v = b - a
    diff = a[None] - a[:, None]
    den = _cross(v[:, None], v[None])
    den[abs(den) < 1.0e-9] = np.nan
    f = _cross(diff, v[None]) / den
    valid = (f >= -1.0e-7) & (f <= 1.0 + 1.0e-7)
    i, j = np.nonzero(valid & valid.T)
    pts = [a, b, a[i] + v[i] * f[i, j, None]]
    # Add ring samples for reconstruction of the vacuum potential.
    for r in np.linspace(0.0, 6.0, round(3 * scale) + 1):
        t = np.linspace(0.0, np.pi, max(2, round(r * 1.6 * scale) + 1))
        pts.append(r * np.column_stack((np.cos(t), np.sin(t))))
    for start, delta in zip(a, v):
        step = min(14.0, 3.0 + np.linalg.norm(start + delta / 2) * 0.09) / scale
        pts.append(
            start + np.linspace(0.0, 1.0, int(np.ceil(np.linalg.norm(delta) / step)) + 1)[:, None] * delta
        )
    xy = _unique(np.vstack(pts))
    # Make a common polygonal mesh. Split intersecting edges, then bisect
    # any missing constraints until each edge is a triangle side.
    segments = []
    for start, delta in zip(a, v):
        t = (xy - start) @ delta / (delta @ delta)
        ok = (
            (abs(_cross(xy - start, delta)) < 3.0e-7 * np.linalg.norm(delta))
            & (t >= -1.0e-6)
            & (t <= 1.0 + 1.0e-6)
        )
        ids = np.flatnonzero(ok)[np.argsort(t[ok])]
        segments.extend(zip(ids[:-1], ids[1:]))
    for _ in range(20):
        tri = Delaunay(xy)
        adjacent = set()
        for row in tri.simplices:
            for j in range(3):
                adjacent.add(tuple(sorted((row[j - 1], row[j]))))
        needed = set(tuple(sorted(e)) for e in segments)
        missing = needed - adjacent
        if not missing:
            if not symmetric:
                return xy, tri.simplices
            right = tri.simplices[xy[tri.simplices, 0].mean(axis=1) > 0]
            if xy[right, 0].min() < -1.0e-8:
                raise ValueError("Unresolved symmetry edge in EELS mesh")
            ids = np.unique(right)
            local = np.searchsorted(ids, right)
            one = xy[ids]
            mirror = np.arange(len(one))
            positive = one[:, 0] > 0
            mirror[positive] = len(one) + np.arange(positive.sum())
            return np.vstack((one, one[positive] * [-1, 1])), np.vstack((local, mirror[local[:, ::-1]]))
        missing = np.array(sorted(missing))
        n = np.arange(len(missing)) + len(xy)
        xy = np.vstack((xy, xy[missing].mean(axis=1)))
        segments = list(needed & adjacent) + list(zip(missing[:, 0], n)) + list(zip(n, missing[:, 1]))
    raise ValueError("Could not recover the EELS material boundaries")


def _longitudinal(scale):
    g, p = layout(), parts()
    prism = p["tapered_prism"]
    at = {name: z for z, name in g.stations}
    lo, hi = at["Prism in"], at["Prism out"]
    ends = [(lo, hi, prism["prism_end_insulation_mm"], prism["prism_winding_overhang_mm"])]
    for i in range(1, 11):
        centre = at[f"M{i:02d}"]
        m = p[f"multipole_{i:02d}"]
        half = m["magnetic_support_length_mm"] / 2
        outside = min(m["housing_length_mm"] / 2 - half, 0.2 + np.ptp(recipe()["m12"]["coil_y_mm"]))
        ends.append((centre - half, centre + half, 0.2, outside))
    corners = [-90.0, 0.0, g.s[-1], g.s[-1] + 55.0]
    for l, r, inner, outer in ends:
        corners.extend([l - outer, l - inner, l, r, r + inner, r + outer])
    corners = sorted(set(corners))
    nodes = []
    for x, y in zip(corners, corners[1:]):
        mid = 0.5 * (x + y)
        near = min(min(abs(mid - l), abs(mid - r)) for l, r, *_ in ends)
        step = 4.0 if near <= 18.0 else 9.0 if 0.0 < mid < g.s[-1] else 24.0
        nodes.extend(np.linspace(x, y, 1 + int(np.ceil((y - x) * scale / step)))[:-1])
    return np.array(nodes + [corners[-1]]), ends, g.radius


def _gradients(xy, tri):
    vertex = xy[tri]
    area2 = _cross(vertex[:, 1] - vertex[:, 0], vertex[:, 2] - vertex[:, 0])
    if area2.min() < 1.0e-10:
        raise ValueError("Degenerate triangle in magnetic mesh")
    edge = np.roll(vertex, -1, axis=1) - np.roll(vertex, 1, axis=1)
    grad = edge[:, :, ::-1] * [1.0, -1.0] / area2[:, None, None]
    return grad, area2 / 2


def _transverse(xy, tri, kind, radius, params):
    """Integrate transverse and axial stiffness, and T against test gradients."""
    grad, area = _gradients(xy, tri)
    x, y = centre = xy[tri].mean(axis=1).T
    iron = np.zeros(len(x), bool)
    for piece in sections("prism" if kind == "prism" else "quad"):
        if kind != "air" and piece.material == "iron":
            iron |= Polygon(piece.xy_mm).contains_points(centre.T * ([1, 1] if kind == "prism" else [-1, 1]))
    metric = 1.0 + x / radius if kind == "prism" else np.ones_like(x)
    # The three Gauss points integrate a degree-two polynomial exactly.
    mu = np.where(iron, params["relative_permeability"], 1.0)
    w = mu * area
    stiff = (grad @ grad.transpose(0, 2, 1)) * (w * metric)[:, None, None]
    f = np.full((3, 3), 1.0 / 6) + np.eye(3) * 0.5
    m = 1.0 + (xy[tri, 0] @ f) / radius if kind == "prism" else np.ones((len(x), 3))
    mass = np.einsum("ij,jk,lj->kil", f, w[None] / (3 * m.T), f)

    def sparse(values):
        row = np.broadcast_to(tri[:, :, None], values.shape)
        return coo_matrix(
            (values.ravel(), (row.ravel(), row.transpose(0, 2, 1).ravel())), (len(xy), len(xy))
        ).tocsr()

    # Project closed rectangular winding functions. T is also present in
    # the enclosed iron neck. Its curl vanishes there.
    forces = []

    def load(v):
        local = (grad @ (v * (w * metric)[:, None])[:, :, None]).ravel()
        return np.bincount(tri.ravel(), weights=local, minlength=len(xy))

    if kind != "quad":
        a = params["prism"]
        lo, hi = a["coil_x_mm"]
        base, top = a["coil_y_mm"]
        strength = (
            np.clip((hi - abs(x)) / (hi - lo), 0.0, 1.0) * (y > base) * (y < top) * a["turns"] / (top - base)
        )
        forces.append(load(np.column_stack((0.0 * x, strength))))
    if kind != "prism":
        a = params["m12"]
        lo, hi = a["coil_x_mm"]
        base, top = a["coil_y_mm"]
        field = np.zeros((3, len(x), 2))
        for k in range(12):
            phi = k * np.pi / 6.0
            normal = np.array([-np.cos(phi), np.sin(phi)])
            r = normal @ centre
            side = abs(normal[0] * y - normal[1] * x)
            strength = (
                np.clip((top - side) / (top - base), 0.0, 1.0) * (r > lo) * (r < hi) * a["turns"] / (hi - lo)
            )
            for j, order in enumerate((2, 1, 3)):
                field[j] += np.sin(order * phi) * strength[:, None] * normal
        forces.extend(load(t) for t in field)
    return sparse(stiff), sparse(mass), np.array(forces).T


def _assemble(xy, tri, s, ends, radius):
    free = xy[:, 1] > 1.0e-8
    data = {}
    for kind in ("air", "quad", "prism"):
        k, m, f = _transverse(xy, tri, kind, radius, recipe())
        data[kind] = k[free][:, free], m[free][:, free], f[free]
    rhs = np.zeros((len(s), free.sum(), len(DRIVES)))
    diagonal, adjacent = [], []
    for i, (a, b) in enumerate(zip(s, s[1:])):
        d, z = b - a, 0.5 * (a + b)
        kind = "air"
        for j, (lo, hi, inner, outer) in enumerate(ends):
            if lo <= z <= hi:
                kind = "prism" if j == 0 else "quad"
                break
        k, mass, f = data[kind]
        block = k * (d / 3.0) + mass / d
        if i:
            diagonal[-1] = diagonal[-1] + block
        else:
            diagonal.append(block)
        diagonal.append(block)
        adjacent.append(k * (d / 6.0) - mass / d)
        for j, (lo, hi, inner, outer) in enumerate(ends):
            if not lo - outer < z < hi + outer:
                continue
            mask = np.clip(
                (np.minimum(np.array([a, b]) - lo, hi - np.array([a, b])) + outer) / (outer - inner), 0.0, 1.0
            )
            w = (mask.sum() + mask) * d / 6.0
            if j == 0:
                rhs[i : i + 2, :, 0] += w[:, None] * f[:, 0]
            else:
                rhs[i : i + 2, :, j::10] += w[:, None, None] * f[:, -3:]
    return free, diagonal, adjacent, rhs


def _eliminate(diag, adj, rhs):
    """Exact block Cholesky. All coils and both sides of every interface couple."""
    factors = []

    def solve(l, b):
        return solve_triangular(l, b, lower=True, check_finite=False, overwrite_b=True)

    v = rhs.copy()

    def dense(block):
        return block.copy(order="F") if isinstance(block, np.ndarray) else block.toarray(order="F")

    for i, block in enumerate(diag):
        schur = dense(block)
        if i:
            w = solve(factors[-1], dense(adj[i - 1]))
            schur -= w.T @ w
            v[i] -= w.T @ v[i - 1]
        factors.append(cholesky(schur, lower=True, overwrite_a=True, check_finite=False))
        v[i] = solve(factors[-1], v[i])
    for i in reversed(range(len(v))):
        if i + 1 < len(v):
            v[i] -= solve(factors[i], adj[i] @ v[i + 1])
        v[i] = solve_triangular(factors[i], v[i], lower=True, trans="T", check_finite=False)
    res = -rhs.copy()
    for i, m in enumerate(diag):
        res[i] += m @ v[i]
        if i:
            res[i] += adj[i - 1] @ v[i - 1]
            res[i - 1] += adj[i - 1] @ v[i]
    relative = np.linalg.norm(res, axis=(0, 1)) / np.linalg.norm(rhs, axis=(0, 1))
    if not np.all(relative < 2.0e-8):
        raise ArithmeticError("Joint 3D magnetic residual too large")
    return v, float(relative.max())


def _bore(xy, unknown):
    # Odd in y by symmetry. Project nodal magnetic potential on smooth
    # local polynomials, differentiating the same potential for all three
    # components. Longitudinal derivatives come from actual 3-D slices.
    x, y = xy.T
    keep = (x * x + y * y < 6.1**2) & (y > 0.01)
    x, y = x[keep], y[keep]
    design = np.stack([y, x * y, x * x * y, y**3, x**3 * y, x * y**3], axis=1)
    if np.linalg.matrix_rank(design) != design.shape[1]:
        raise ValueError("Bore sampling is rank deficient")
    values = -mu_0 * 1.0e3 * unknown[:, keep]
    c = np.linalg.pinv(design) @ values
    error = np.linalg.norm(design @ c - values, axis=(0, 1)) / np.linalg.norm(values, axis=(0, 1))
    return c, error


def solve(scale=2.0, threads=PROFILE_THREADS, *, section_scale=2.0, experimental_mesh=False):
    from .eels_layers import assemble

    if scale not in (1, 2) or not 1.0 <= section_scale <= 3.0:
        raise ValueError("Choose axial level 1 or 2 and transverse resolution from 1 to 3")
    if experimental_mesh:
        levels = 10 + int(scale)
        xy, tri = _mesh(section_scale, symmetric=True)
        s, ends, radius = _longitudinal(2.0)
    else:
        if (scale, section_scale, threads) != (2, 2.0, PROFILE_THREADS):
            raise ValueError(
                "The operating EELS mesh is fixed. Use an explicit experimental mesh for studies."
            )
        mesh = eels_mesh.load()
        xy, tri, s = mesh["points"], mesh["triangles"], mesh["s"]
        ends, radius, levels = mesh["ends"], float(mesh["radius"]), int(mesh["levels"])
    print(f"Joint 3D magnetostatics / {len(s) * len(xy):,} nodes / {len(DRIVES)} winding modes", flush=True)
    with threadpool_limits(limits=threads, user_api="blas"):
        free, diagonal, adjacent, rhs = assemble(xy, tri, s, ends, radius, levels)
        potential, error = _eliminate(diagonal, adjacent, rhs)
        c, fit = _bore(xy[free], potential)
    report = dict(
        version=VERSION,
        mesh_id="experimental" if experimental_mesh else eels_mesh.FIXED_METADATA["mesh_id"],
        mesh_sha256=None if experimental_mesh else eels_mesh.MESH_SHA256,
        blas_threads=threads,
        inputs_sha256=inputs_sha256(),
        nodes=len(s) * len(xy),
        elements=(len(s) - 1) * len(tri),
        dofs=int(free.sum() * len(s)),
        residual=error,
        scale=scale,
        section_scale=section_scale,
        transverse_nodes=len(xy),
        observation_planes=len(s),
        subdivisions=2**levels,
        max_layer_mm=float(np.diff(s).max() / (2**levels)),
        before_condensation_elements=(len(s) - 1) * len(tri) * (2**levels),
        radius_mm=radius,
        max_fit_relative=float(fit.max()),
        fit_relative=fit.tolist(),
        drives=DRIVES,
        method="Layer-condensed triangular-prism FEM, T/Omega, odd median plane, zero normal outer flux",
    )
    data = dict(s=s, coefficients=c, points=xy, triangles=tri, free=free, potential=potential)
    if not experimental_mesh:
        eels_mesh.verify(report, data)
    return report, data


def _checksum(data):
    h = hashlib.sha256()
    for key in sorted(data):
        h.update(key.encode())
        h.update(np.ascontiguousarray(data[key]).data)
    return h.hexdigest()


def save(path, scale=2.0, threads=PROFILE_THREADS, *, section_scale=2.0, experimental_mesh=False):
    meta, data = solve(scale, threads, section_scale=section_scale, experimental_mesh=experimental_mesh)
    meta["digest"] = _checksum(data)
    with Path(path).open("xb") as f:
        np.savez(f, metadata=json.dumps(meta), **data)
    print(f"Relative magnetic residual {meta['residual']:.3g}", flush=True)


def read(path, *, require_fixed=False):
    with np.load(path, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        data = {key: archive[key] for key in archive.files if key != "metadata"}
    if (
        meta["inputs_sha256"] != inputs_sha256()
        or meta["version"] != VERSION
        or meta["drives"] != DRIVES
        or meta["digest"] != _checksum(data)
    ):
        raise ValueError("Stale or inconsistent 3D field archive")
    if require_fixed or meta.get("mesh_id") == eels_mesh.FIXED_METADATA["mesh_id"]:
        eels_mesh.verify(meta, data)
    return meta, data


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument(
        "--experimental-mesh", action="store_true", help="Enable independent remeshing for numerical studies"
    )
    parser.add_argument("--scale", type=float, default=2.0)
    parser.add_argument("--section-scale", type=float, default=2.0)
    parser.add_argument(
        "--threads", type=int, default=PROFILE_THREADS, help="BLAS threads for the magnetic solve"
    )
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("Choose a positive thread count")
    save(
        args.path,
        args.scale,
        threads=args.threads,
        section_scale=args.section_scale,
        experimental_mesh=args.experimental_mesh,
    )
