"""Solve the full-column nonlinear magnetic field with the installed gun shield.

The old potential, when provided, seeds Newton on the new conforming mesh.
Both bore tables are extracted only from the newly converged full-column solution.
"""

import argparse
import os
from pathlib import Path

import psutil

from native_paths import ROOT


def startup(directory, requested_cpus=None):
    process = psutil.Process()
    allowed = sorted(process.cpu_affinity())
    count = min(len(allowed), max(1, (os.cpu_count() or 2) // 2))
    # The installed CAD admission imports the GUI's numerical policy. Initialize
    # it on the host allowance before pinning this worker to its already divided
    # slice so it cannot divide the assigned processors a second time.
    selected = allowed[:count]
    if requested_cpus is not None:
        selected = [int(value) for value in requested_cpus.split(",")]
        if (
            not selected
            or len(set(selected)) != len(selected)
            or len(selected) > count
            or not set(selected).issubset(allowed)
        ):
            raise ValueError(
                "Requested CPU IDs must fit the available bounded allocation"
            )
    os.environ.setdefault("OMP_THREAD_LIMIT", str(len(selected)))
    from temsim.cpu_resources import initialize_cpu_resources

    initialize_cpu_resources()
    process.cpu_affinity(selected)
    os.environ["TEMSIM_NANOPROBE_FEM_OUTPUT"] = str(directory)
    import common

    print(
        "CPU affinity",
        process.cpu_affinity(),
        "OpenMP team limit",
        os.environ["OMP_THREAD_LIMIT"],
        "process private-memory limit GiB",
        common.memory_budget / 2**30,
        flush=True,
    )
    return common


def transfer_initial_guess(common, parent, child, target):
    from magnetic import ng
    import numpy as np

    parent_mesh = parent / "mesh2.vol.gz"
    parent_solution = parent / "magnetic2-p2.sol"
    metadata = common.read(parent / "mesh2.json")
    receipt = common.read(parent / "magnetic2-p2.json")
    current = common.read(common.OUT / "magnetic-input.json")
    seed = common.read(parent / "magnetic-input.json")

    def column_solids(snapshot):
        return [
            s
            for s in snapshot["recipe"]["solids"]
            if not s.get("field_region", "").startswith("feg_accelerator/")
        ]

    if (
        seed["current_A"] != current["current_A"]
        or seed["recipe"]["sources"] != current["recipe"]["sources"]
        or column_solids(seed) != column_solids(current)
        or metadata["input_sha256"] != common.sha(parent / "magnetic-input.json")
    ):
        raise ValueError(
            "The starting potential uses other coil currents, winding supports, or column materials"
        )
    if (
        common.sha(parent_mesh) != metadata["sha256"]
        or common.sha(parent_solution) != receipt["solution_sha256"]
        or receipt["mesh_sha256"] != metadata["sha256"]
        or receipt["order"] != 2
    ):
        raise ValueError(
            "The specified starting solution is not a verified native P2 field"
        )
    old_mesh = ng.Mesh(str(parent_mesh))
    old = ng.GridFunction(ng.H1(old_mesh, order=2, dirichlet="exterior"))
    old.Load(str(parent_solution))
    space = ng.H1(child, order=2, dirichlet="exterior")
    guess = ng.GridFunction(space)
    basis = ng.GridFunction(space)
    coords = child.ngmesh.Coordinates()
    nvert = len(coords)
    edges = np.array([[v.nr for v in edge.vertices] for edge in child.edges], np.int32)
    if space.ndof != nvert + len(edges):
        raise ValueError("The native P2 hierarchy changed")
    basis.vec.FV().NumPy()[nvert:] = 1
    # For a straight P2 tetrahedron only its own edge mode survives on the
    # midpoint, with universal normalization irrespective of edge orientation.
    sample = np.unique(np.linspace(0, len(edges) - 1, min(2048, len(edges)), dtype=int))
    midpoint_values = basis(
        child(*coords[edges[sample]].mean(axis=1).T, tol=1e-11)
    ).ravel()
    edge_basis_value = float(np.median(midpoint_values))
    if abs(edge_basis_value) < 0.01 or not np.allclose(
        midpoint_values, edge_basis_value, rtol=1e-6, atol=1e-9
    ):
        raise ValueError("Unexpected straight P2 edge basis at the midpoint")
    values = guess.vec.FV().NumPy()
    for start in range(0, nvert, 20000):
        end = min(start + 20000, nvert)
        values[start:end] = old(old_mesh(*coords[start:end].T)).ravel()
    for start in range(0, len(edges), 20000):
        stop = min(start + 20000, len(edges))
        indices = edges[start:stop]
        points = coords[indices].mean(axis=1)
        values[nvert + start : nvert + stop] = (
            old(old_mesh(*points.T)).ravel() - values[indices].mean(axis=1)
        ) / edge_basis_value
        if start % 400000 == 0:
            print(
                "Projected initial P2 edge coefficients",
                stop,
                "/",
                len(edges),
                flush=True,
            )
    values[~np.array(list(space.FreeDofs()), bool)] = 0.0
    if not np.isfinite(values).all():
        raise ValueError("Transferred potential contains invalid coefficients")
    guess.Save(str(target))
    return dict(
        parent_mesh_sha256=metadata["sha256"],
        parent_solution_sha256=receipt["solution_sha256"],
        initial_guess_only=True,
        vertex_count=nvert,
        edge_count=len(edges),
    )


def named_material_volumes(mesh, meta, volumes):
    import numpy as np

    names = mesh.GetMaterials()
    cells = mesh.ngmesh.Elements3D().NumPy()["index"]
    regions = {}
    for body, material_groups in meta["named_regions"].items():
        indices = [i + 1 for i, group in enumerate(names) if group in material_groups]
        volume = float(volumes[indices].sum())
        if volume <= 0:
            raise ValueError(f"Active material {body} has no finite-element volume")
        regions[body] = dict(
            netgen_domains=indices,
            mesh_volume_m3=volume,
            tetrahedra=int(np.isin(cells, indices).sum()),
        )
    return regions


def fixed_native_mesh(common, *, stage):
    """Stage the pinned Netgen volume with the live winding loads, or verify it before solving."""
    from shutil import copyfile
    from excitation_field import _amplitudes
    from temsim.fem.illumination_mesh import rebuild_mesh

    common.inputs()  # Validate the live excitation and geometry pair.
    path = common.OUT / "magnetic-input.json"
    source, meta = rebuild_mesh(common.read(path), _amplitudes)
    meta.update(input_sha256=common.sha(path), excitation_sha256=common.sha(common.excitation_file()))
    native = common.OUT / "mesh2.vol.gz"
    receipt = common.OUT / "mesh2.json"
    if stage and not native.exists() and not receipt.exists():
        copyfile(source, native)
        common.write(receipt.name, meta)
    if common.read(receipt) != meta or common.sha(native) != meta["sha256"]:
        raise ValueError("Fixed magnetic mesh or winding loads differ from this capture")
    print("Verified fixed 3-D magnetic mesh", meta["sha256"], flush=True)


def make_native_mesh(common):
    import numpy as np
    import ngsolve as ng
    from netgen.read_gmsh import ReadGmsh
    from gun_refinement import mark, material_volumes
    from magnetic_coordinates import exit_from_tip_mm
    from mesh import generate

    out = common.OUT
    recipe, _ = common.inputs()
    gun_exit_mm = exit_from_tip_mm(recipe)
    expected = [s["field_region"] for s in recipe["solids"] if s.get("field_region")]
    target = out / "mesh2.vol.gz"
    mesh_meta = out / "mesh2.json"
    current_input = common.sha(out / "magnetic-input.json")
    if mesh_meta.exists():
        meta = common.read(mesh_meta)
        if meta["input_sha256"] != current_input:
            raise ValueError(
                "The existing mesh is tied to another material recipe; use a fresh directory"
            )
        if (
            meta.get("mesh_format") == "netgen-gun-shield"
            and common.sha(target) == meta["sha256"]
        ):
            return
    else:
        generate(2, resolve_gun_bore=True)
    meta = common.read(mesh_meta)
    raw = out / "mesh2.msh"
    if common.sha(raw) != meta["sha256"] or set(expected) != set(meta["named_regions"]):
        raise ValueError("Incomplete full-column CAD mesh or gun material mapping")
    mesh = ng.Mesh(ReadGmsh(str(raw)))
    ng.SetNumThreads(len(psutil.Process().cpu_affinity()))
    volumes = material_volumes(mesh)
    history = []
    cap_limited = False
    trial = out / "mesh2-before-local-refinement.vol.gz"
    for iteration in range(24):
        selected = mark(mesh, 6.0, 1.85, gun_exit_mm)
        n = int(selected.sum())
        print("L3 bore sizes", iteration, mesh.ne, n, flush=True)
        if not n:
            break
        mesh.ngmesh.Save(str(trial))
        mesh.SetRefinementFlags(selected)
        mesh.Refine()
        if mesh.ne > 2_750_000:
            del mesh
            mesh = ng.Mesh(str(trial))
            cap_limited = True
            break
        history.append(n)
    else:
        raise RuntimeError("The gun or C1 bore did not reach the saved L3 refinement")
    stats = material_volumes(mesh)
    np.testing.assert_allclose(stats, volumes, rtol=2e-10, atol=1e-17)
    mesh.ngmesh.Save(str(target))
    meta.update(
        mesh_format="netgen-gun-shield",
        source_gmsh_sha256=meta["sha256"],
        sha256=common.sha(target),
        cells=mesh.ne,
        nodes=mesh.nv,
        mark_gun_mm=6.0,
        mark_c1_mm=1.85,
        refinement_flags=history,
        named_material_volumes=named_material_volumes(mesh, meta, stats),
        resource_limited_bisection=cap_limited,
        remaining_L3_target_flags=int(mark(mesh, 6.0, 1.85, gun_exit_mm).sum()),
    )
    common.write("mesh2.json", meta)


def make_coarse_mesh(common):
    """Use the standard full-column sizes and identical sleeve CAD as the comparison."""
    from netgen.read_gmsh import ReadGmsh
    import ngsolve as ng
    from mesh import generate
    from gun_refinement import material_volumes

    out = common.OUT
    coarse = out / "mesh1.vol.gz"
    if not (out / "mesh1.json").exists():
        generate(1, sizing_level=2)
    metadata = common.read(out / "mesh1.json")
    if metadata["input_sha256"] != common.sha(out / "magnetic-input.json"):
        raise ValueError("The coarse reference mesh uses a different recipe")
    if metadata.get("mesh_format") == "netgen-gun-shield":
        if metadata["sha256"] != common.sha(coarse):
            raise ValueError("The stored native coarse mesh changed")
        return
    raw = out / "mesh1.msh"
    source_hash = common.sha(raw)
    if source_hash != metadata["sha256"]:
        raise ValueError("Original conforming full-column Gmsh mesh changed")
    original = ng.Mesh(ReadGmsh(str(raw)))
    original.ngmesh.Save(str(coarse))
    meta = {
        key: metadata[key]
        for key in (
            "materials",
            "lifts",
            "named_regions",
            "input_sha256",
            "excitation_sha256",
        )
    }
    meta.update(
        mesh_format="netgen-gun-shield",
        source_gmsh_sha256=source_hash,
        sha256=common.sha(coarse),
        cells=original.ne,
        nodes=original.nv,
        refinement_flags=[],
        named_material_volumes=named_material_volumes(
            original, metadata, material_volumes(original)
        ),
    )
    common.write("mesh1.json", meta)


def solve_and_extract(common, parent, level, tables_only=False):
    import gc
    import magnetic
    from magnetic_coordinates import exit_from_tip_mm
    from bore import build
    import ngsolve as ng

    out = common.OUT
    meta = common.read(out / f"mesh{level}.json")
    if level == 2 and meta.get("remaining_L3_target_flags") != 0:
        raise ValueError(
            "The default mesh has not reached the saved gun and C1 bore sizes"
        )
    identity = dict(
        mesh_sha256=meta["sha256"],
        order=2,
        recipe_sha256=common.sha(out / "magnetic-input.json"),
    )
    name = f"magnetic{level}-p2"
    final = out / (name + ".json")
    if not final.exists():
        if tables_only:
            raise ValueError("A verified full-column potential must be solved first")
        if (
            parent
            and (parent / "mesh2.vol.gz").exists()
            and exit_from_tip_mm(common.read(parent / "magnetic-input.json")["recipe"])
            == exit_from_tip_mm(common.inputs()[0])
            and not (out / (name + ".partial.json")).exists()
        ):
            mesh = ng.Mesh(str(out / f"mesh{level}.vol.gz"))
            transferred = transfer_initial_guess(
                common, parent, mesh, out / (name + ".partial.sol")
            )
            common.write(name + "-initial-guess.json", transferred)
            common.write(name + ".partial.json", identity)
            del mesh
            gc.collect()
        magnetic.solve(level, 2, reuse_factor=True, inexact_newton=True)
    receipt = common.read(final)
    if (
        receipt["order"] != 2
        or not 0
        <= receipt["relative_residual"]
        < common.DEFAULTS["magnetic"]["relative_residual"]
        or receipt["mesh_sha256"] != meta["sha256"]
        or receipt["solution_sha256"] != common.sha(out / (name + ".sol"))
        or meta["input_sha256"] != identity["recipe_sha256"]
    ):
        raise ValueError(
            "The archived field does not match the current gun material mesh"
        )
    if receipt.get("material_model") != "linear" and any(
        s["outside_table_fraction"] > 1e-14
        for s in receipt["constitutive_range"].values()
    ):
        raise ValueError("Converged field leaves the admitted material B-H tables")
    bore_meta = out / (name + "-bore.json")
    if bore_meta.exists():
        b = common.read(bore_meta)
        from temsim.physics.hard_edge_lens import hard_edge_settings
        edge_settings = hard_edge_settings(common.DEFAULTS.get("hard_edge"))
        edge = b.get("hard_edge_lens") or {}
        basis = out / (name + "-windings.npz")
        edge_current = (edge_settings is None and not edge) or (
            edge_settings is not None and edge.get("decomposition") == "linear-winding-superposition-v1"
            and basis.is_file() and common.sha(basis) == edge.get("basis_sha256")
        )
        if (
            b.get("column_vacuum_continuation_radius_mm")
            and edge_current
            and b["solution_sha256"] == receipt["solution_sha256"]
            and all(
                common.sha(out / (name + "-" + part + ".npz"))
                == b[part + "_table_sha256"]
                for part in ("gun", "column")
            )
        ):
            return
    build(level, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--cpu-list",
        help="Optional comma-separated logical CPUs (at most eight and half the host count)",
    )
    parser.add_argument(
        "--parent", type=Path, help="Optional native mesh and solved potential for a Newton initial guess"
    )
    parser.add_argument("--level", type=int, choices=(1, 2), default=2)
    parser.add_argument(
        "--stage", choices=("mesh", "solve", "tables", "all"), default="all"
    )
    args = parser.parse_args()
    common = startup(args.output.resolve(), args.cpu_list)
    from capture import capture_gun_geometry
    from native_model_limits import validate_installed_model

    from temsim.fem.profiles import input_file

    validate_installed_model()
    point = common.read(common.BASE_PROFILE)
    expected = capture_gun_geometry(input_file(point, "geometry_recipe"))
    saved = common.OUT / "magnetic-input.json"
    if saved.is_file():
        if common.read(saved) != expected:
            raise ValueError(
                "The output capture differs from the currently installed FEG, winding or material definitions"
            )
    else:
        common.write(saved.name, expected)
    from temsim.fem.illumination_mesh import fixed_rebuild
    if args.level == 2 and fixed_rebuild(common.BASE_PROFILE):
        fixed_native_mesh(common, stage=args.stage in ("mesh", "all"))
    elif args.stage in ("mesh", "all"):
        if args.level == 2:
            make_native_mesh(common)
        else:
            make_coarse_mesh(common)
    if args.stage in ("tables", "solve", "all"):
        solve_and_extract(
            common, args.parent.resolve() if args.parent else None, args.level, args.stage == "tables"
        )


if __name__ == "__main__":
    main()
