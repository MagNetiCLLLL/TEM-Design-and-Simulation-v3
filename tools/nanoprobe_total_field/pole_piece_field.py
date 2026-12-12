"""Re-solve the Nanoprobe P2 magnetostatic problem and sample its meridional plane."""

import argparse
import json
import os
from pathlib import Path
from shutil import copyfile
from tempfile import TemporaryDirectory

import native_paths  # Locate the installed application resources for a standalone invocation.
from temsim.fem.profiles import current_total_profile, input_file, load_profile


def prepare(common, point):
    for key in ("geometry_recipe", "mesh_recipe", "mesh", "excitation"):
        source = input_file(point, key)
        copyfile(source, common.OUT / source.name)
    solution = input_file(point, "solution")
    prior = load_profile(input_file(point, "solution_receipt"))
    if (prior["order"] != 2 or prior["solution_sha256"] != common.sha(solution)
            or prior["mesh_sha256"] != common.sha(common.OUT / "mesh2.vol.gz")):
        raise ValueError("Starting potential does not belong to the selected P2 mesh")
    prefix = "magnetic2-p2"
    copyfile(solution, common.OUT / (prefix + ".partial.sol"))
    common.write(prefix + ".partial.json", dict(mesh_sha256=prior["mesh_sha256"],
                 order=2, recipe_sha256=common.sha(common.OUT / "magnetic-input.json")))
    return prior


def pole_regions(snapshot, shift):
    """Bounds of the round-lens pole pieces, taken from their meshed CAD profiles."""
    regions = {}
    for solid in snapshot["recipe"]["solids"]:
        shape = solid["shape"]
        if shape["kind"] != "revolve":
            continue
        name = snapshot["region_names"][int(solid["name"][1:])].split("/")[0]
        if not name.endswith(("_lower_pole", "_upper_pole")):
            continue
        lens = name.rsplit("_", 2)[0]
        profile = shape["section_zr_mm"]
        z0 = min(point[0] for point in profile) + shift
        z1 = max(point[0] for point in profile) + shift
        radius = max(point[1] for point in profile)
        region = regions.get(lens)
        if region is None:
            label = lens.replace("_", " ").replace("tl", "TL")
            regions[lens] = dict(label=label[0].upper() + label[1:], z_min_mm=z0,
                                 z_max_mm=z1, radius_mm=radius)
        else:
            region["z_min_mm"] = min(region["z_min_mm"], z0)
            region["z_max_mm"] = max(region["z_max_mm"], z1)
            region["radius_mm"] = max(region["radius_mm"], radius)
    return sorted(regions.values(), key=lambda item: item["z_min_mm"])


def section_metadata(common, prior, receipt, mesh_info, snapshot, names, shift):
    recipe = snapshot["recipe"]
    model = receipt.get("material_model", "nonlinear_bh")
    return dict(
        label="Nanoprobe Normal · pole-piece magnetostatic FEM", plane="Y = 0 mm",
        working_point="Nanoprobe Normal", solver=receipt["formulation"], order=receipt["order"],
        cells=mesh_info["cells"], dofs=receipt["dofs"], relative_residual=receipt["relative_residual"],
        mesh_sha256=mesh_info["sha256"], solution_sha256=receipt["solution_sha256"],
        geometry_sha256=snapshot["geometry_sha256"], gun_exit_z_mm=shift,
        initial_solution_sha256=prior["solution_sha256"], initial_relative_residual=prior["relative_residual"],
        corrections=len(receipt["iterations"]), particle_tracking=False,
        field_plane="xz", grid_axis_order=["x_mm", "z_mm"], field_components=["Bx", "By", "Bz"],
        coordinates="axial millimetres from emitting tip; signed transverse X in millimetres",
        field_units="T", material_names=names, magnetic_solids=len(recipe["solids"]),
        magnetization="linear permeability" if model == "linear" else "isotropic nonlinear B-H curves",
        winding_channels=len(recipe["sources"]),
        pole_regions=pole_regions(snapshot, shift), excitation_sha256=common.sha(common.excitation_file()),
    )


def publish(common, arrays, info, receipt, output, *, include_solution=True):
    with TemporaryDirectory(dir=output.parent) as directory:
        from numpy import savez_compressed

        stage = Path(directory)
        section = stage / "section.npz"
        solution = stage / "field.sol"
        log = stage / "solver.json"
        savez_compressed(section, **arrays, metadata_json=json.dumps(info, allow_nan=False))
        if include_solution:
            copyfile(common.OUT / "magnetic2-p2.sol", solution)
        saved = dict(receipt, section_sha256=common.sha(section),
                     initial_solution_sha256=info["initial_solution_sha256"],
                     initial_relative_residual=info["initial_relative_residual"],
                     geometry_sha256=info["geometry_sha256"], excitation_sha256=info["excitation_sha256"])
        log.write_text(json.dumps(saved, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if include_solution:
            solution.replace(output.with_suffix(".sol"))
        section.replace(output)
        log.replace(output.with_suffix(".json"))


def export_section(common, prior, output):
    import numpy as np
    from scipy.constants import mu_0
    from magnetic import setup
    from magnetic_coordinates import exit_from_tip_mm

    receipt = common.read(common.OUT / "magnetic2-p2.json")
    potential = common.OUT / "magnetic2-p2.sol"
    if (not receipt["iterations"] or receipt["solution_sha256"] != common.sha(potential)
            or (prior is not None and (receipt["solution_sha256"] == prior["solution_sha256"]
                                      or receipt["relative_residual"] >= prior["relative_residual"]))):
        raise ValueError("Expected a newly converged and independently updated potential")
    mesh, _, u, H, _, mu, _, _, meta = setup(2, 2)
    u.Load(str(potential))
    B = mu_0 * mu * H
    recipe, _ = common.inputs()
    shift = exit_from_tip_mm(recipe)
    import ngsolve as ng
    names = ["air", *sorted({m[0] for m in meta["materials"].values()} - {"air"})]
    mat = mesh.MaterialCF({key: names.index(material) for key, (material, _) in meta["materials"].items()})
    # Sample inside the exterior, including the whole projector train. Use the
    # same emitting-tip coordinates as the workbench's material-field rays.
    z_mm = np.arange(0.0, shift + 2250.0 + 0.25, 0.5)
    x_mm = np.arange(-125.0, 125.0 + 0.25, 0.5)
    values = np.empty((len(x_mm), len(z_mm), 3), np.float32)
    materials = np.empty(values.shape[:2], np.uint8)
    with ng.TaskManager():
        for i in range(0, len(x_mm), 4):
            x, z = np.broadcast_arrays(x_mm[i:i + 4, None], z_mm[None, :] - shift)
            points = mesh(x.ravel() * 0.001, np.zeros(x.size), z.ravel() * 0.001, tol=1e-11)
            field = B(points).reshape(*x.shape, 3)
            if not np.isfinite(field).all():
                raise ValueError("Section extends outside the admitted mesh")
            values[i:i + len(x)] = field
            materials[i:i + len(x)] = mat(points).reshape(x.shape)
    snapshot = common.read(common.OUT / "magnetic-input.json")
    info = section_metadata(common, prior or receipt, receipt, meta, snapshot, names, shift)
    if prior is None:
        info.update(label="Hard-Edge Lens FEM · native pole-piece field", working_point="Rebuilt FEM")
    arrays = dict(z_mm=z_mm, x_mm=x_mm, bx_t=values[..., 0], by_t=values[..., 1],
                  bz_t=values[..., 2], material_id=materials, material_names=np.asarray(names))
    publish(common, arrays, info, receipt, output, include_solution=prior is not None)
    print(json.dumps(info), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path, help="New directory for a full native solve and its convergence receipt")
    parser.add_argument("--output", type=Path, required=True, help="Destination for the numerical cross-section NPZ")
    parser.add_argument("--section-only", action="store_true", help="Export an already converged P2 field")
    args = parser.parse_args()
    work = args.work.resolve()
    if args.output.suffix.lower() != ".npz":
        parser.error("Provide a .npz destination for the field section")
    if not args.section_only and work.exists() and any(work.iterdir()):
        parser.error("Choose an empty working directory")
    work.mkdir(parents=True, exist_ok=True)
    profile = current_total_profile()
    os.environ["TEMSIM_NANOPROBE_FEM_PROFILE"] = str(profile)
    from gun_shield_field import startup
    common = startup(work)
    if args.section_only:
        export_section(common, None, args.output.resolve())
        return
    point = load_profile(profile)
    prior = prepare(common, point)
    from magnetic import solve
    solve(2, 2, reuse_factor=True, inexact_newton=True, relative_tolerance=2e-10)
    export_section(common, prior, args.output.resolve())


if __name__ == "__main__":
    main()
