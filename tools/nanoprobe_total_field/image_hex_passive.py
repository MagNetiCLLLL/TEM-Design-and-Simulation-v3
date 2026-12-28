"""Passive-iron sensitivity of the two image hexapoles in a common 3D sector.

Both windings have independent right-hand sides. The two sets of pole
centres are aligned for this check to preserve the 30-degree sector. A
second solve adds all five round stages and the objective return circuit
to the same mesh. No hard edges enter either solve.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix, kron
from scipy.sparse.linalg import splu

from temsim.fem.image_column import CENTRES, sections
from temsim.fem.image_hex_fem import HexField, _axes, _operators, _source, design
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_field import _extract
from temsim.fem.resources import limit_worker
from temsim.magnetic_materials import MU0


def layout():
    profile = load_profile(default_fem_profile())
    origin, _, _, _, recipe = _extract(profile)
    blocks = sections()["iron"]
    for key, row in json.loads(recipe)["iron"].items():
        if key.startswith("objective_"):
            blocks[key] = dict(mu_r=row["mu_r"], zr_mm=[[z+origin, r] for z, r in row["zr_mm"]])
    return blocks, profile["specimen_upper_surface_z_mm"]


def grid(scale, padding):
    """Put element edges at material corners. Sample sloping faces at the element centre."""
    blocks, sample = layout()
    d = design()
    r, theta, local = _axes(d, scale, padding)
    corners = np.vstack([b["zr_mm"] for b in blocks.values()])
    r = np.unique(np.r_[r[r <= d["return_outer_mm"]], corners[:, 1]])
    extra = [r[-1]]
    while extra[-1]*1.3 < padding:
        extra.append(extra[-1]*(1.+.2/scale))
    r = np.unique(np.r_[r, extra, padding])
    # Keep symmetric fringe resolution through the nearest TL entrance.
    local = local[local < 24.5]
    local = np.r_[local, 25.]
    z = list(corners[:, 0])+[sample-1., sample, sample+1.]
    for tag in ("HP1", "HP2"):
        z.extend(CENTRES[tag]+np.r_[-local[:0:-1], local])
    z = np.unique(np.round(z, 10))
    # Resolve the air gaps at the pole tips. The largest enclosure and
    # long air spans may be meshed more coarsely.
    inner = []
    for a, b in zip(z[:-1], z[1:]):
        h = 1.8 if any(abs(.5*(a+b)-v) <= 25. for v in CENTRES.values()) else 8.
        n = max(1, int(np.ceil(scale*(b-a)/h)))
        inner.extend(np.linspace(a, b, n+1)[:-1])
    extra = [0.]
    step = 1.
    while extra[-1]+1.4*step < padding:
        extra.append(extra[-1]+step)
        step *= 1.+.2/scale
    extra.append(padding)
    z = np.r_[z[0]-np.array(extra[:0:-1]), inner, z[-1]+np.array(extra)]
    return (r, theta, z), blocks, sample


def material(axes, blocks, passive):
    from matplotlib.path import Path as Boundary
    r, _, z = axes
    radius, axial = np.meshgrid(.5*(r[1:]+r[:-1]), .5*(z[1:]+z[:-1]), indexing="ij")
    bulk, poles = np.ones_like(radius), np.zeros_like(radius)
    d = design()
    tip, inner, outer = d["tip_radius_mm"], d["return_inner_mm"], d["return_outer_mm"]
    for key in ("HP1", "HP2"):
        offset = abs(axial-CENTRES[key])
        shell = (radius > inner) | (offset > d["endcap_start_mm"])
        bulk[shell & (radius > tip) & (radius < outer) & (offset < d["endcap_stop_mm"])] = d["relative_permeability"]
        poles[(radius > tip) & (radius < inner) & (offset < d["pole_half_length_mm"])] = d["relative_permeability"]-1.
    if passive:
        centre = np.column_stack((axial.ravel(), radius.ravel()))
        for block in blocks.values():
            mask = Boundary(block["zr_mm"]).contains_points(centre).reshape(radius.shape)
            bulk[mask] = block["mu_r"]
    return bulk, poles


def stiffness(axes, mu, stop):
    """Q1 tensor product with elementwise permeability in the meridional plane."""
    r, theta, z = axes
    kt, mt, _ = _operators(theta, (0., stop))
    i, j = np.nonzero(mu)
    h, g = np.diff(r)[i], np.diff(z)[j]
    a, b = r[i], r[i+1]
    x, w = np.polynomial.legendre.leggauss(5)
    t = .5*(x+1.)
    shape = np.stack((1.-t, t))
    def mass(factors):
        return np.einsum("nk,ik,jk,k->nij", factors, shape, shape, .5*w)
    def tensor(s, t):
        return np.einsum("nij,nkl->nikjl", s, t).reshape(len(i), 4, 4)
    radius = a[:, None]+h[:, None]*t
    stencil = np.array([[1., -1.], [-1., 1.]])
    kr = (.5*(a+b)/h)[:, None, None]*stencil
    kz = (1./g)[:, None, None]*stencil
    mz = g[:, None, None]*np.array([[2., 1.], [1., 2.]])/6.
    meridian = tensor(kr, mz)+tensor(mass(h[:, None]*radius), kz)
    angle = tensor(mass(h[:, None]/radius), mz)
    elements = (i*len(z)+j)[:, None]+np.array([0, 1, len(z), len(z)+1])
    n = len(r)*len(z)
    rows = np.broadcast_to(elements[:, :, None], meridian.shape)
    def matrix(local):
        values = local*mu[i, j, None, None]
        return coo_matrix((values.ravel(), (rows.ravel(), rows.transpose(0, 2, 1).ravel())),
                          shape=(n, n)).tocsr()
    return kron(matrix(meridian), mt, format="csr")+kron(matrix(angle), kt, format="csr")


def excitation(axes, centre):
    """Reflect the one-sided source load across the centre node."""
    r, theta, z = axes
    d = design()
    load = np.zeros((len(r), len(theta), len(z)))
    index = np.arange(len(z))
    mid = np.flatnonzero(z == centre).item()
    for node in (index[mid:], index[mid::-1]):
        local = abs(z[node]-centre)
        subaxes = r, theta, local
        air = ((0., r[-1]), (0., theta[-1]), (0., local[-1]))
        pole = ((d["tip_radius_mm"], d["return_inner_mm"]), (0., np.deg2rad(d["pole_half_angle_deg"])),
                (0., d["pole_half_length_mm"]))
        rhs = _source(subaxes, d, air)+(d["relative_permeability"]-1.)*_source(subaxes, d, pole)
        load[:, :, node] += rhs.reshape(len(r), len(theta), len(local))
    return load.transpose(0, 2, 1).ravel()


def solve(axes, blocks, passive):
    r, theta, z = axes
    shell, poles = material(axes, blocks, passive)
    matrix = stiffness(axes, shell, theta[-1])+stiffness(axes, poles, np.deg2rad(design()["pole_half_angle_deg"]))
    rhs = np.column_stack([excitation(axes, CENTRES[tag]) for tag in ("HP1", "HP2")])
    shape = (len(r), len(z), len(theta))
    free = np.arange(np.prod(shape)).reshape(shape)[1:-1, 1:-1, :-1].ravel()
    reduced = matrix[free][:, free].tocsc()
    reduced.eliminate_zeros()
    print("Round iron", passive, "unknowns", len(free), flush=True)
    lu = splu(reduced, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0., options={"SymmetricMode": True})
    answer = np.zeros_like(rhs)
    answer[free] = lu.solve(rhs[free])
    residual = np.linalg.norm(reduced @ answer[free]-rhs[free], axis=0)/np.linalg.norm(rhs[free], axis=0)
    if not np.all(residual < 1.e-8):
        raise ValueError("Passive-iron FEM residual exceeds tolerance")
    return [HexField(r, theta, z, solution.reshape(shape).transpose(0, 2, 1), float(error), len(free))
            for solution, error in zip(answer.T, residual, strict=True)]


def record(field, tag, sample):
    from scipy.interpolate import CubicSpline
    theta = np.linspace(0., np.pi/6., 121)
    peak = {}
    for radius in (1., 2.5):
        vector = field.bore_components(radius, theta, [sample])
        peak[str(radius)] = float(np.max(np.linalg.norm(vector, axis=-1)))
    # The integral of the m=3 harmonic on the measurement cylinder gives
    # the integrated on-axis coefficient when the end fields vanish.
    z = field.z-CENTRES[tag]
    tube = CubicSpline(z, -3000.*MU0*field.harmonic(2.5)/2.5**3)
    before, after = tube.integrate(-30., 0.), tube.integrate(0., 30.)
    return dict(sample_sector_peak_T_per_A=peak, central_integral_T_mm_A=before+after,
                half_difference_fraction=(before-after)/(before+after),
                relative_residual=field.relative_residual, unknowns=field.unknowns)


def evaluate(scale, padding):
    axes, blocks, sample = grid(scale, padding)
    row = dict(mesh_scale=scale, padding_mm=padding, mesh_r_theta_z=[len(a) for a in axes],
               specimen_z_mm=sample)
    tags = ("HP1", "HP2")
    for key, active in (("pair", False), ("pair_TL_OL", True)):
        fields = solve(axes, blocks, active)
        result = row[key] = {tag: record(f, tag, sample) for tag, f in zip(tags, fields, strict=True)}
        print(key, result, flush=True)
    row["integral_change_fraction"] = {
        tag: row["pair_TL_OL"][tag]["central_integral_T_mm_A"]/row["pair"][tag]["central_integral_T_mm_A"]-1.
        for tag in tags}
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="New JSON file")
    args = parser.parse_args()
    limit_worker()
    if args.out.exists():
        raise FileExistsError(args.out)
    report = dict(scope="3D Q1 sensitivity at fixed HP excitations. Both hexapole meridians aligned to allow a common "
                        "sector. Axial symmetry about the individual midplanes is released. Passive TL and OL bodies "
                        "are represented by cell-centre material selection, including stepped sloping faces. "
                        "Identical meshes with and without round iron. No transport windows. Integrated normal "
                        "coefficient estimated over +/-30 mm from the 2.5 mm vacuum cylinder. Numerical estimates "
                        "for this sensitivity case only. The commissioned optical solve uses isolated hexapoles.",
                  rows=[evaluate(.65, 1600.), evaluate(1., 2400.)])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
