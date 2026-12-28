"""Build a local axisymmetric P2 objective FEM basis from the installed iron.

Use metres for the variational solve and mm for input sections. The nine
objective iron parts and two series packs come from the selected FEM
instrument. All ring sources are finite cross-section azimuthal currents.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_field import _extract
from temsim.magnetic_materials import MU0

# Bounds in (z1,z2,r1,r2) mm. Retain the original 2.88 mm clear radius.
# Three annuli above the holder and four on the outside of the two noses.
RINGS = [
    (-5.55, -4.25, 7.45, 9.45),
    (-3.98, -2.90, 5.65, 7.15),
    (-2.57, -2.08, 3.02, 4.72),
    (-1.99, -1.50, 3.02, 4.72),
    (-1.41, -.92, 3.02, 4.72),
    (2.90, 3.98, 5.65, 7.15),
    (4.25, 5.55, 7.45, 9.45),
]


def geometry(profile):
    origin, _, windows, _, blob = _extract(profile)
    receipt = json.loads(blob)
    window = windows["OL"]
    center = np.mean(window["gap_from_tip_mm"])
    iron = {}
    for key, row in receipt["iron"].items():
        if key.startswith("objective_"):
            coords = np.asarray(row["zr_mm"])+[origin-center, 0.]
            iron[key] = dict(row, zr_mm=coords.round(9).tolist())
    series = []
    for row in receipt["packs"]["OL"]:
        bounds = [row["start"]+origin-center, row["stop"]+origin-center, row["inner"], row["outer"]]
        series.append(dict(zr_bounds_mm=np.round(bounds, 9).tolist(), turns=row["turns"]))
    if len(iron) != 9 or len(series) != 2 or center != 1599.2 or window["bore_radius_mm"] != 2.88:
        raise ValueError("Check the auxiliary winding clearance for this objective")
    return dict(center_mm=center, iron=iron, series=series, rings_mm=RINGS,
                support_mm=window["window_from_tip_mm"], model="isolated-linear-axisymmetric-P2")


def mesh(spec, pitch, padding):
    import gmsh
    gmsh.initialize()
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        gmsh.model.add("objective")
        occ = gmsh.model.occ
        domain = occ.addRectangle(-207.7-padding, 0., 0., 415.4+2*padding, 85.+padding)
        parts, region = [], []
        for row in spec["iron"].values():
            points = [occ.addPoint(z, r, 0.) for z, r in row["zr_mm"]]
            edges = [occ.addLine(i, j) for i, j in zip(points, points[1:]+points[:1])]
            parts.append((2, occ.addPlaneSurface([occ.addCurveLoop(edges)])))
            region.append((row["mu_r"], -1, 0.))
        for group, items in enumerate([spec["series"]]+[[dict(zr_bounds_mm=b, turns=1)]
                                                        for b in spec["rings_mm"]]):
            for row in items:
                a, b, c, d = row["zr_bounds_mm"]
                parts.append((2, occ.addRectangle(a, c, 0., b-a, d-c)))
                region.append((1., group, row["turns"]*1.e6/((b-a)*(d-c))))
        _, tags = occ.fragment([(2, domain)], parts)
        occ.synchronize()
        materials = {}
        for surfaces, item in zip(tags[1:], region):
            for _, tag in surfaces:
                if tag in materials:
                    raise ValueError("Iron or winding overlap")
                materials[tag] = item
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        f = gmsh.model.mesh.field
        fid = f.add("MathEval")
        f.setString(fid, "F", f"{pitch}*(1+0.023*x*x+0.084*(y-3)^2)"
                    f"/(1+0.0011*(x*x+y*y)) + 0.16*Max(0,Sqrt(x*x+y*y)-225)")
        f.setAsBackgroundMesh(fid)
        gmsh.model.mesh.generate(2)
        gmsh.model.mesh.setOrder(2)
        ids, xyz, _ = gmsh.model.mesh.getNodes()
        order = np.argsort(ids)
        zr = xyz.reshape(-1, 3)[order, :2]
        blocks = []
        for _, tag in gmsh.model.getEntities(2):
            _, _, nodes = gmsh.model.mesh.getElements(2, tag)
            tri = np.searchsorted(ids[order], nodes[0].reshape(-1, 6))
            mu, src, density = materials.get(tag, (1., -1, 0.))
            blocks.append((tri, np.tile([mu, src, density], (len(tri), 1))))
        triangles, properties = map(np.vstack, zip(*blocks))
        fixed = (zr[:, 1] < 1.e-8) | (zr[:, 1] > 85.+padding-1.e-8) | (abs(zr[:, 0]) > 207.7+padding-1.e-8)
        return zr, triangles, properties, ~fixed
    finally:
        gmsh.finalize()


def _shape(lam):
    a, b, c = lam.T
    return np.column_stack((lam*(2*lam-1), 4*a*b, 4*b*c, 4*c*a))


def solve(zr, triangles, properties, free, sources):
    """Integrate r curl(A_phi) curl(v_phi) / mu = r J_phi v_phi."""
    points = zr[triangles[:, :3]]*.001
    mu, group, density = properties.T
    edge = points[:, 1:]-points[:, :1]
    area = .5*abs(np.linalg.det(edge))
    grad = np.linalg.inv(edge).transpose(0, 2, 1)
    grad = np.concatenate((-grad.sum(axis=1, keepdims=True), grad), axis=1)
    local = np.zeros((len(area), 6, 6))
    load = np.zeros((len(area), 6))
    for a, weight in ((.445948490915965, .223381589678011), (.091576213509771, .109951743655322)):
        for k in range(3):
            lam = np.roll([a, a, 1.-2*a], k)
            r = points[:, :, 1] @ lam
            values = _shape(lam[None])[0]
            i, j = [0, 1, 2], [1, 2, 0]
            d = np.concatenate((grad*(4*lam-1.)[:, None],
                                4.*(grad[:, i]*lam[j, None]+grad[:, j]*lam[i, None])), axis=1)
            d[:, :, 1] += values/r[:, None]
            v = area*r*weight
            local += (d @ d.transpose(0, 2, 1))*(v/(MU0*mu))[:, None, None]
            load += (v*density)[:, None]*values
    ind = triangles.ravel()
    matrix = coo_matrix((local.ravel(), (np.repeat(ind, 6), np.tile(triangles, (1, 6)).ravel())),
                        shape=(len(zr), len(zr))).tocsc()[free][:, free]
    rhs = np.column_stack([np.bincount(ind, weights=(load*(group == g)[:, None]).ravel(),
                                        minlength=len(zr))[free] for g in range(sources)])
    result = np.zeros((len(zr), sources))
    # The Dirichlet problem is positive definite. Preserve the symmetric
    # ordering across the large air-to-iron jump to avoid excessive fill.
    factor = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                  options=dict(SymmetricMode=True))
    result[free] = factor.solve(rhs)
    residuals = np.linalg.norm(matrix @ result[free]-rhs, axis=0)/np.linalg.norm(rhs, axis=0)
    turns = [float(area[group == g] @ density[group == g]) for g in range(sources)]
    if max(residuals) > 1.e-7 or not np.isfinite(result).all():
        raise ArithmeticError("Failed P2 objective solve")
    return result, residuals, turns


def extract(zr, triangles, values):
    """Interpolate the solved vector potential on a closed vacuum cylinder."""
    from matplotlib.tri import Triangulation
    length, radius, n = 64., 2.82, 4096
    z = np.arange(n)*(length/n)-length/2
    corners = triangles[:, :3]
    idx, tri = np.unique(corners, return_inverse=True)
    finder = Triangulation(*zr[idx].T, triangles=tri.reshape(-1, 3)).get_trifinder()
    rz = np.column_stack((z, np.full(n, radius)))
    element = finder(*rz.T)
    if min(element) < 0:
        raise ValueError("Missing bore trace")
    vertices = zr[corners[element]]
    bc = np.linalg.solve((vertices[:, 1:]-vertices[:, :1]).transpose(0, 2, 1),
                         (rz-vertices[:, 0])[..., None])[:, :, 0]
    lam = np.column_stack((1.-bc.sum(axis=1), bc))
    az = np.einsum("ij,ijk->ik", _shape(lam), values[triangles[element]])
    # The support is inside |z| < 11 mm. Taper the distant trace to
    # suppress an end discontinuity before cylindrical harmonic extension.
    az *= (.5+.5*np.cos(np.pi*np.clip((abs(z)-24.)/8., 0., 1.)))[:, None]
    return dict(radius_mm=radius, period_mm=length, a_Tm=az)


def build(pitch, padding):
    spec = geometry(load_profile(default_fem_profile()))
    z, t, props, free = mesh(spec, pitch, padding)
    print("P2 nodes", len(z), "triangles", len(t), flush=True)
    v, residuals, turns = solve(z, t, props, free, 1+len(spec["rings_mm"]))
    if not np.allclose(turns, [sum(p["turns"] for p in spec["series"])]+[1.]*len(spec["rings_mm"]),
                       rtol=1.e-10, atol=0.):
        raise ArithmeticError("Winding area or turn mismatch")
    record = dict(spec, pitch_mm=pitch, padding_mm=padding, nodes=len(z), elements=len(t),
                  relative_residuals=residuals.tolist(), integrated_turns=turns)
    return dict(**extract(z, t, v), metadata=json.dumps(record, sort_keys=True, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pitch", type=float, default=.08)
    parser.add_argument("--padding", type=float, default=260.)
    args = parser.parse_args()
    if args.output.exists() or args.pitch <= 0 or args.padding <= 0:
        parser.error("Use a fresh path and positive mesh dimensions")
    from temsim.fem.resources import limit_worker
    limit_worker()
    result = build(args.pitch, args.padding)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with args.output.open("xb") as f:
        np.savez_compressed(f, **result)
    print(result["metadata"], hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
