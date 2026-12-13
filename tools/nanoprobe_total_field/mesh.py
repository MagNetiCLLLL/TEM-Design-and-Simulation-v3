"""Conforming 3-D mesh of pole materials and the support of volumetric winding sources."""

from common import DEFAULTS, OUT, excitation_file, inputs, refinement_arguments, write, sha
import gmsh
import numpy as np
from temsim.physics.probe_corrector_fem import _occ_solid
from magnetic_coordinates import exit_from_tip_mm


def generate(level, *, resolve_gun_bore=False, sizing_level=None, refinement_ring_mm=None):
    recipe, drives = inputs()
    sizing_level = level if sizing_level is None else sizing_level
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 1)
    gmsh.option.setNumber("General.Verbosity", 3)
    gmsh.option.setNumber("General.NumThreads", 6)
    gmsh.model.add("total_field")
    cad = gmsh.model.occ
    gun_exit = exit_from_tip_mm(recipe)
    upstream = -270.0 - gun_exit
    volume = cad.addBox(-340, -340, upstream, 680, 680, 2390.0 - upstream)
    shapes = [_occ_solid(cad, s["shape"]) for s in recipe["solids"]]
    labels = [(s["material"], s.get("field_region")) for s in recipe["solids"]]
    lifts = [{"kind": "none"}]

    def add(tag, desc):
        shapes.append(tag)
        labels.append(len(lifts))
        lifts.append(desc)

    for key, row in recipe["sources"].items():
        ni = drives[key] * row["turns"]
        if not ni:
            continue
        if row["kind"] == "round":
            ((z0, z1),) = row["intervals"]
            ri, ro = row["inner"], row["outer"]
            add(
                cad.addCylinder(0, 0, z0, 0, 0, z1 - z0, ri),
                dict(kind="disk", amp=ni * 1000 / (z1 - z0)),
            )
            env = cad.addCylinder(0, 0, z0, 0, 0, z1 - z0, ro)
            hole = cad.addCylinder(0, 0, z0, 0, 0, z1 - z0, ri)
            shell = cad.cut([(3, env)], [(3, hole)])[0][0][1]
            add(shell, dict(kind="annulus", amp=ni * 1000 / (z1 - z0), ri=ri, ro=ro))
            continue
        for coil in row["coils"]:
            assert coil["family"] == "radial_rectangle"
            u = coil["radial_start_mm"]
            du = coil["radial_end_mm"] - u
            z = coil["center_z_mm"]
            angle = np.deg2rad(coil["azimuth_deg"])
            width = coil["outer_width_mm"] / 2
            height = coil["outer_height_mm"] / 2
            w = coil["window_width_mm"] / 2
            h = coil["window_height_mm"] / 2
            inner = np.array([[-w, -h], [w, -h], [w, h], [-w, h]])
            outer = np.array(
                [[-width, -height], [width, -height], [width, height], [-width, height]]
            )
            direction = [float(np.cos(angle)), float(np.sin(angle))]
            for side in (-1, 0, 1, 2, 3):
                if side == -1:
                    section = inner
                else:
                    j = (side + 1) % 4
                    section = np.array([outer[side], outer[j], inner[j], inner[side]])
                pts = [cad.addPoint(u, v, z + b) for v, b in section]
                edges = [cad.addLine(i, j) for i, j in zip(pts, pts[1:] + pts[:1])]
                face = cad.addPlaneSurface([cad.addWire(edges)])
                vol = next(
                    tag for dim, tag in cad.extrude([(2, face)], du, 0, 0) if dim == 3
                )
                cad.rotate([(3, vol)], 0, 0, 0, 0, 0, 1, angle)
                add(
                    vol,
                    dict(
                        kind="rect",
                        side=side,
                        direction=direction,
                        z=z,
                        w=w,
                        h=h,
                        W=width,
                        H=height,
                        amp=ni * coil["current_sign"] * 1000 / du,
                    ),
                )
    print("fragment", len(shapes), flush=True)
    _, mapping = cad.fragment([(3, volume)], [(3, t) for t in shapes])
    cad.synchronize()
    groups = {t: ["air", [], None] for d, t in mapping[0] if d == 3}
    for desc, items in zip(labels, mapping[1:], strict=True):
        for dim, t in items:
            if dim != 3:
                continue
            if isinstance(desc, tuple):
                if groups[t][0] != "air":
                    raise ValueError("Intersecting magnetic bodies")
                groups[t][0], groups[t][2] = desc
            else:
                groups[t][1].append(desc)
    combinations = {}
    for t, (mat, lift, field_region) in groups.items():
        combinations.setdefault((mat, tuple(sorted(lift)), field_region), []).append(t)
    metadata = {}
    named_regions = {}
    for i, ((mat, lift, field_region), ids) in enumerate(combinations.items(), 1):
        gmsh.model.addPhysicalGroup(3, ids, i, f"region{i}")
        metadata[f"region{i}"] = [mat, list(lift)]
        if field_region:
            named_regions.setdefault(field_region, []).append(f"region{i}")
    outside = []
    for _, s in gmsh.model.getEntities(2):
        if len(gmsh.model.getAdjacencies(2, s)[0]) == 1:
            outside.append(s)
    gmsh.model.addPhysicalGroup(2, outside, 1, "exterior")
    settings = DEFAULTS["magnetic"]
    for name, v in {
        "Mesh.MeshSizeExtendFromBoundary": 0,
        "Mesh.MeshSizeFromCurvature": (
            22 if sizing_level == 1 else settings["curvature_elements"]
        ),
        "Mesh.MinimumCircleNodes": (
            24 if sizing_level == 1 else settings["minimum_circle_nodes"]
        ),
        "Mesh.MeshSizeMax": settings["exterior_max_size_mm"],
        "Mesh.Algorithm3D": 1,
        "Mesh.MshFileVersion": 2.2,
    }.items():
        gmsh.option.setNumber(name, v)
    core = gmsh.model.mesh.field.add("MathEval")
    # Tight in the observed part of the column, coarse only in the remote exterior.
    scale = 1 if sizing_level == 1 else settings["fine_size_factor"]
    size = (
        f"{scale}*({settings['axis_size_before_scaling_mm']}+"
        f"{settings['radial_size_slope']}*Sqrt(x*x+y*y)+{settings['axial_size_slope']}*"
        f"(Max(0,{settings['fine_start_local_mm']}-z)+Max(0,z-{settings['fine_end_local_mm']})))"
    )
    if resolve_gun_bore:
        # Direct OCC meshing avoids repeatedly bisecting long upstream air
        # simplices that meet the new thin cylindrical sleeve.
        gun = f"3.0+0.48*Max(0,Sqrt(x*x+y*y)-16)+0.5*(Max(0,{-30-gun_exit:g}-z)+Max(0,z))"
        c1 = "0.99+0.095*Sqrt(x*x+y*y)+0.5*(Max(0,-20-z)+Max(0,z-119))"
        size = f"Min({size},Min({gun},{c1}))"
    if refinement_ring_mm is not None:
        # A fine circumferential spacing at a short bevel avoids long slivers
        # between its two circular edges, without refining the whole column.
        ring_z, ring_r, edge = refinement_ring_mm
        if not np.isfinite(refinement_ring_mm).all() or min(ring_r, edge) <= 0:
            raise ValueError("Invalid ring refinement")
        distance = f"Sqrt((Sqrt(x*x+y*y)-({ring_r:g}))^2+(z-({ring_z:g}))^2)"
        size = f"Min({size},{edge:g}+0.55*{distance})"
    gmsh.model.mesh.field.setString(core, "F", size)
    gmsh.model.mesh.field.setAsBackgroundMesh(core)
    print("meshing", len(groups), "volumes", flush=True)
    gmsh.model.mesh.generate(3)
    # Scale coordinates at export. NGSolve operators and current densities use SI.
    gmsh.option.setNumber("Mesh.ScalingFactor", 0.001)
    path = OUT / f"mesh{level}.msh"
    gmsh.write(str(path))
    n = len(gmsh.model.mesh.getNodes()[0])
    nt = sum(len(v) for v in gmsh.model.mesh.getElements(3)[1])
    gmsh.finalize()
    write(
        f"mesh{level}.json",
        dict(
            materials=metadata,
            lifts=lifts,
            named_regions=named_regions,
            nodes=n,
            cells=nt,
            sha256=sha(path),
            input_sha256=sha(OUT / "magnetic-input.json"),
            excitation_sha256=sha(excitation_file()),
        ),
    )
    print(n, nt, flush=True)


if __name__ == "__main__":
    generate(refinement_arguments(include_order=False).level)
