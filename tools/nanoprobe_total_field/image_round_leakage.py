"""Incremental leakage of the five round image-corrector coils in a 3-D FE sector.

All magnets in this solve are linear. The unexcited OL iron is left in place
to calculate its response to each downstream current. Air is continuous:
there are no clipping windows, fitted lenses or magnetic field tables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import gmsh
import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import splu
from scipy.integrate import trapezoid

from temsim.fem.image_column import ROUND, CENTRES, sections, transfer_profiles
from temsim.fem.image_hex_fem import design
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_field import _extract
from temsim.magnetic_materials import MU0
from temsim.paths import project_root


def layout(include_hex_returns):
    profile = load_profile(default_fem_profile())
    origin, _, _, _, recipe = _extract(profile)
    spec = sections()
    packs = [p for ps in spec["packs"].values() for p in ps]
    for key, p in zip(ROUND, packs, strict=True):
        if (p["start"]+p["stop"])/2 != CENTRES[key]:
            raise ValueError("Unexpected transfer pack ordering")
    for name, row in json.loads(recipe)["iron"].items():
        if name.startswith("objective_"):
            spec["iron"][name] = dict(mu_r=row["mu_r"], zr_mm=[[z+origin, r] for z, r in row["zr_mm"]])
    if include_hex_returns:
        d = design()
        bore, inner, outer = d["tip_radius_mm"], d["return_inner_mm"], d["return_outer_mm"]
        a, b = d["endcap_start_mm"], d["endcap_stop_mm"]
        for key in ("HP1", "HP2"):
            section = [(-b, bore), (-b, outer), (b, outer), (b, bore), (a, bore),
                       (a, inner), (-a, inner), (-a, bore)]
            spec["iron"][key] = dict(mu_r=d["relative_permeability"],
                                     zr_mm=[[CENTRES[key]+z, r] for z, r in section])
    return spec["iron"], packs, profile["specimen_upper_surface_z_mm"]


def mesh_section(iron, packs, sample, pitch, padding):
    """Fragment the r-z section only to generate a boundary-conforming sweep."""
    ends = np.concatenate([row["zr_mm"] for row in iron.values()])
    z0, z1 = ends[:, 0].min()-padding, ends[:, 0].max()+padding
    ro = ends[:, 1].max()+padding
    gmsh.initialize([], readConfigFiles=False)
    try:
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.option.setNumber("General.NumThreads", 1)
        occ = gmsh.model.occ
        box = occ.addRectangle(0, z0, 0, ro, z1-z0)
        bodies = []
        mus = []
        for row in iron.values():
            pts = [occ.addPoint(r, z, 0) for z, r in row["zr_mm"]]
            edges = [occ.addLine(i, j) for i, j in zip(pts, pts[1:]+pts[:1])]
            bodies.append((2, occ.addPlaneSurface([occ.addCurveLoop(edges)])))
            mus.append(row["mu_r"])
        for p in packs:
            z = (p["start"]+p["stop"])/2
            a, b = p["inner"], p["outer"]
            # Break the air at all discontinuities of the imposed H field.
            bodies.append((2, occ.addRectangle(0, z-1, 0, a, 2)))
            for lo, hi in ((p["start"], z-1), (z-1, z+1), (z+1, p["stop"])):
                bodies.append((2, occ.addRectangle(a, lo, 0, b-a, hi-lo)))
        for z in [sample, *[CENTRES[k] for k in ROUND]]:
            for dz in (-2., 0., 2.):
                bodies.append((0, occ.addPoint(0, z+dz, 0)))
        _, mapping = occ.fragment([(2, box)], bodies)
        occ.synchronize()
        region = {tag: mu for group, mu in zip(mapping[1:], mus) for dim, tag in group if dim == 2}
        mesh = gmsh.model.mesh
        for pt in gmsh.model.getEntities(0):
            r, z, _ = gmsh.model.getValue(*pt, [])
            if r > ro-1.e-7 or z < z0+1.e-7 or z > z1-1.e-7:
                h = padding/6
            elif r < 5 and (abs(z-sample) < 4 or any(abs(z-CENTRES[k]) < 4 for k in ROUND)):
                h = pitch/4
            else:
                h = pitch*(1. if z > 1810 else 2.)
            mesh.setSize([pt], h)
        mesh.generate(2)
        ids, xyz, _ = mesh.getNodes()
        rz = np.empty((ids.max()+1, 2))
        rz[ids] = xyz.reshape(-1, 3)[:, :2]
        triangles, mu = [], []
        for _, tag in gmsh.model.getEntities(2):
            _, nodes = mesh.getElementsByType(2, tag)
            triangles.append(nodes.reshape(-1, 3))
            mu.extend([region.get(tag, 1.)]*(len(nodes)//3))
        ids, raw = np.unique(np.vstack(triangles), return_inverse=True)
        rz = rz[ids]
        fixed = ((rz[:, 0] > ro-1.e-6) | (rz[:, 1] < z0+1.e-6) | (rz[:, 1] > z1-1.e-6))
        return rz, np.sort(raw.reshape(-1, 3), axis=1), np.array(mu), fixed
    finally:
        gmsh.finalize()


def sweep(rz, triangles, mu, fixed, degrees):
    """Split prisms by a common edge ordering, collapsing the nodes at r=0."""
    is_axis = rz[:, 0] < 1.e-8
    a = np.deg2rad(degrees/2)
    x, y = rz[:, 0]*np.cos(a), rz[:, 0]*np.sin(a)
    minus = np.column_stack((x, -y, rz[:, 1]))
    plus = np.column_stack((x, y, rz[:, 1]))
    xyz = np.vstack((minus, plus[~is_axis]))
    top = np.arange(len(rz))
    top[~is_axis] = len(rz)+np.arange((~is_axis).sum())
    tets, permeability = [], []
    for i in range(3):
        use = ~is_axis[triangles[:, i]]
        tri = triangles[use]
        tets.append(np.column_stack((tri[:, :i+1], top[tri[:, i:]])))
        permeability.append(mu[use])
    return xyz, np.vstack(tets), np.concatenate(permeability), np.r_[fixed, fixed[~is_axis]]


def source(xyz, p):
    """H source in A/mm per ampere, curl = uniform azimuthal J in the pack.

    Start from H_z = N*(b-r)/((b-a)*height) in the winding, N/height
    inside, zero outside. A gradient relocates the interior strip to
    +/-1 mm in the air gap, avoiding subtraction of large fields in iron.
    """
    r = np.hypot(xyz[:, 0], xyz[:, 1])
    dz = xyz[:, 2]-(p["start"]+p["stop"])/2
    h, turns = p["stop"]-p["start"], p["turns"]
    a, b = p["inner"], p["outer"]
    hr = (turns/(b-a))*(np.clip(dz/h, -.5, .5)-np.clip(dz/2, -.5, .5))*((r > a) & (r < b))
    hz = (turns/2)*np.clip((b-r)/(b-a), 0., 1.)*(abs(dz) < 1)
    return np.column_stack((hr[:, None]*xyz[:, :2]/np.maximum(r[:, None], 1.e-12), hz))


def potential(xyz, cells, mu, fixed, packs):
    """P1 scalar potential on tetrahedra, zero normal B at sector faces.

    H = H_source - grad(psi). Integrate div(B) = 0 weakly. Only the
    remote radial and axial box faces fix psi = 0.
    """
    tet = xyz[cells]
    centre = tet.mean(axis=1)
    edges = tet[:, 1:]-tet[:, :1]
    weights = mu*abs(np.linalg.det(edges))/6.
    basis = np.linalg.inv(edges).transpose(0, 2, 1)
    grad = np.concatenate((-basis.sum(axis=1, keepdims=True), basis), axis=1)
    local = (grad @ grad.transpose(0, 2, 1))*weights[:, None, None]
    n = len(xyz)
    rows = np.broadcast_to(cells[:, :, None], local.shape)
    matrix = coo_matrix((local.ravel(), (rows.ravel(), rows.transpose(0, 2, 1).ravel())),
                        shape=(n, n)).tocsc()[~fixed][:, ~fixed]
    rhs = np.empty((n, len(packs)))
    for j, p in enumerate(packs):
        imposed = source(centre, p)
        if np.any(imposed[mu != 1]):
            raise ValueError("Source intersects magnetic iron")
        loads = np.einsum("tij,tj,t->ti", grad, imposed, weights)
        rhs[:, j] = np.bincount(cells.ravel(), weights=loads.ravel(), minlength=n)
    answer = np.zeros_like(rhs)
    lu = splu(matrix, permc_spec="COLAMD", diag_pivot_thresh=0.)
    answer[~fixed] = lu.solve(rhs[~fixed])
    error = np.linalg.norm(matrix @ answer[~fixed]-rhs[~fixed], axis=0)/np.linalg.norm(rhs, axis=0)
    if not np.all(error < 1.e-7):
        raise ValueError("Large residual in magnetic potential solve")
    return answer, error


def evaluate(pitch, padding, degrees, include_hex_returns=True):
    iron, packs, sample = layout(include_hex_returns)
    section = mesh_section(iron, packs, sample, pitch, padding)
    xyz, cells, mu, fixed = sweep(*section, degrees)
    print(f"{len(xyz)} nodes, {len(cells)} tetrahedra", flush=True)
    psi, error = potential(xyz, cells, mu, fixed, packs)
    axis = np.flatnonzero(abs(xyz[:, 0]) < 1.e-8)
    axis = axis[np.argsort(xyz[axis, 2])]
    z = xyz[axis, 2]
    # Symmetric slope over one mm, equivalent to the axial mean field.
    def field(station):
        def applied(at):
            return np.array([p["turns"]*np.clip((at-CENTRES[k])/2, -.5, .5) for k, p in zip(ROUND, packs)])
        lo, hi = station-.5, station+.5
        drop = np.array([np.interp(hi, z, f)-np.interp(lo, z, f) for f in psi[axis].T])
        return MU0*1.e3*(applied(hi)-applied(lo)-drop)

    points = np.r_[1380., 1450., 1530., sample-50., sample-20., np.linspace(sample-12., sample, 49)]
    return dict(nodes=len(xyz), tetrahedra=len(cells), degree_width=degrees, hex_returns=include_hex_returns,
                pitch_mm=pitch, padding_mm=padding, relative_residual=error.tolist(),
                upstream_z_mm=points.tolist(), upstream_Bz_T_per_A=[field(v).tolist() for v in points],
                specimen_z_mm=sample, specimen_Bz_T_per_A=field(sample).tolist(),
                direct_centre_Bz_T_per_A=[field(CENTRES[k])[j] for j, k in enumerate(ROUND)],
                section_sha256=hashlib.sha256(json.dumps([iron, packs], sort_keys=True).encode()).hexdigest())


def combine(rows, path):
    projection = json.loads(path.read_text(encoding="utf8"))
    cal = projection["calibration"]
    stage = cal["image_corrector"]
    drives = np.asarray([stage["currents_a"][k] for k in ROUND])
    hex_file = project_root()/"configs/physics/image_hex.json"
    if (cal["branch"] != "normal-b-projection-v3" or stage["z_mm"] != CENTRES
            or stage["round_sha256"] != hashlib.sha256(json.dumps(sections(), sort_keys=True).encode()).hexdigest()
            or stage["hex_sha256"] != hashlib.sha256(hex_file.read_bytes()).hexdigest()
            or not np.isfinite(drives).all()
            or any(stage["currents_a"][k] != projection["field"]["round_transfer_A"][k] for k in ROUND)):
        raise ValueError("Inconsistent corrector geometry or drives")
    basis = np.asarray([r["specimen_Bz_T_per_A"] for r in rows])
    specimen = basis @ drives
    return dict(mode=cal["mode"], detector=cal["detector"], target=cal["target"],
                projection_sha256=hashlib.sha256(path.read_bytes()).hexdigest(), currents_A=drives.tolist(),
                specimen_Bz_T=specimen.tolist(), specimen_Bz_T_by_lens_fine=(basis[-1]*drives).tolist(),
                upstream_Bz_T_fine=(rows[-1]["upstream_Bz_T_per_A"] @ drives).tolist(),
                mesh_and_box_change_T=float(specimen[-1]-specimen[-2]),
                hex_return_change_coarse_T=float(specimen[1]-specimen[0]))


def chart(report, path):
    """Compare the two camera settings and report the separate screen result."""
    from matplotlib.figure import Figure

    runs = report["runs"]
    modes = {(r["mode"], r["detector"]): r for r in report["modes"]}
    camera = [modes[(k, "camera")] for k in ("imaging", "diffraction")]
    screen = modes[("diffraction", "flu_screen")]
    ink, gray = "#152d41", "#465b6b"
    colors = ("#096eab", "#b94c21")
    fig = Figure(figsize=(11.5, 6.6), dpi=145)
    fig.text(.055, .924, "Axial leakage from the five round image lenses", size=18, weight="bold", color=ink)
    fig.text(.055, .881, "3D magnetic-potential FEM   /   Passive objective iron   /   "
             "Signed change in axial field averaged over 1 mm", size=10, color=gray)
    left = fig.add_axes((.079, .405, .397, .361))
    right = fig.add_axes((.581, .405, .351, .361))
    for axis, title in ((left, "Field approaching the specimen"), (right, "At the specimen by winding")):
        axis.set_title(title, fontsize=12, color=ink, weight="bold", pad=14, loc="left")
        axis.spines[:].set_visible(False)
        axis.tick_params(colors=gray, labelsize=9, length=0, pad=6)
        axis.set_axisbelow(True)
        axis.grid(color=gray, alpha=.12, axis="y" if axis == left else "x")
    x = np.array(runs[-1]["upstream_z_mm"])-runs[-1]["specimen_z_mm"]
    local = x >= -12.
    right.axvline(0., lw=.8, color=gray, alpha=.8)
    for i, row in enumerate(camera):
        y = np.array(row["upstream_Bz_T_fine"])[local]*1.e9
        left.plot(x[local], y, lw=2.5, color=colors[i], label=row["mode"].capitalize()+" camera")
        left.plot(0., y[-1], "o", ms=5, color=colors[i])
        values = np.array(row["specimen_Bz_T_by_lens_fine"])*1.e9
        bars = right.barh(np.arange(len(ROUND))+.34*(i-.5), values, color=colors[i], height=.29)
        right.bar_label(bars, padding=4, fontsize=8, color=colors[i], fmt="%+.2f")
    left.set(xlim=(-12., .2), ylim=(0., None))
    left.legend(loc="upper left", frameon=False, fontsize=9, labelcolor=ink)
    left.set_ylabel("Incremental Bz (nT)", color=gray, size=10)
    left.set_xlabel("Distance from specimen (mm)", color=gray, size=10)
    right.set_yticks(np.arange(len(ROUND)), labels=ROUND)
    right.invert_yaxis()
    right.margins(x=.16, y=.02)
    right.set_xlabel("Signed contribution to Bz (nT)", color=gray, size=10)
    table = fig.add_axes((.048, .091, .91, .193))
    table.set_axis_off()
    headings = ["Specimen Bz (nT)", "Coarse, no HP returns", "Coarse, with returns", "Fine, with returns"]
    labels = ["Imaging camera", "Diffraction camera", "Diffraction screen"]
    values = [[label, *[f"{x*1.e9:+.3f}" for x in row["specimen_Bz_T"]]]
              for label, row in zip(labels, [*camera, screen])]
    cells = table.table(cellText=values, colLabels=headings, loc="center", cellLoc="center", bbox=[0, 0, 1, 1])
    for (i, j), cell in cells.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#ddeaf2" if i == 0 else "#f3f7fa")
        cell.set_text_props(color=ink, weight="bold" if i == 0 or j == 3 else "normal", fontsize=9)
    fig.text(.05, .045, "Coarse and fine runs vary both mesh pitch and outer boundary. "
             "HP return rings and end plates are passive. Hexapole coils and legs are excluded.",
             color=gray, size=8.5)
    fig.savefig(path)


def report_for(rows, projections, refined=None):
    report = dict(schema="image-round-leakage-v1", gmsh=gmsh.__version__, order=ROUND, runs=rows,
                  scope="Incremental signed Bz averaged over 1 mm on the vacuum axis. Five simultaneous "
                        "round lens bases plus passive OL iron, with and without passive hexapole return "
                        "rings and end plates. The non-axisymmetric legs, hexapole drives, other hardware "
                        "and OL trim are excluded. The comparison varies mesh pitch and exterior size together. "
                        "This independent check is not fed back into the incident trace.",
                  modes=[combine(rows, path) for path in projections])
    if refined is not None:
        report["refined_fixed_box"] = refined
        for mode in report["modes"]:
            leakage = np.dot(refined["specimen_Bz_T_per_A"], mode["currents_A"])
            mode.update(refined_specimen_Bz_T=float(leakage),
                        refined_fixed_box_change_T=float(leakage-mode["specimen_Bz_T"][-1]))
    # Compare the 1 mm gap averages with the independent A_phi solver used
    # in transport. The A_phi model omits the passive OL and HP returns.
    report["transport_direct_check"] = []
    for pitch in (.5, .25):
        profiles, _ = transfer_profiles(pitch)
        x = np.linspace(-.5, .5, 101)
        values = np.array([trapezoid(p(x)[:, 0], x) for p in profiles])
        report["transport_direct_check"].append(dict(
            pitch_mm=pitch, direct_centre_Bz_T_per_A=values.tolist(),
            sector_over_transport_minus_one=(rows[-1]["direct_centre_Bz_T_per_A"]/values-1.).tolist()))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("projections", nargs="*", type=Path, help="Optional v3 projection receipts")
    parser.add_argument("--chart", type=Path, help="Plot both camera modes and the screen from three receipts")
    parser.add_argument("--refine", action="store_true", help="Repeat at 0.62 mm pitch in the larger air box")
    args = parser.parse_args()
    if args.chart and len(args.projections) != 3:
        parser.error("--chart requires the imaging camera, diffraction camera and screen receipts")
    rows = []
    for settings in [(1.25, 760., 1., False), (1.25, 760., 1., True), (.92, 1020., 1., True)]:
        result = evaluate(*settings)
        rows.append(result)
        print("Specimen axial leakage (T/A)", result["specimen_Bz_T_per_A"], flush=True)
    refined = evaluate(.62, 1020., 1., True) if args.refine else None
    report = report_for(rows, args.projections, refined)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    if args.chart:
        chart(report, args.chart)


if __name__ == "__main__":
    main()
