"""Re-excite one round lens on the conforming, fixed-geometry Nanoprobe P2 mesh."""

import argparse
from math import isclose
from pathlib import Path
from shutil import copyfile

import native_paths
from temsim.fem.profiles import current_total_profile, input_file, load_profile


def set_lifts(mesh, snapshot, lens, current):
    # mesh.generate emits one disk and the following winding annulus for each
    # excited round source, in recipe order. The original region-to-lift map,
    # tetrahedra, winding supports and material curves stay valid at any current.
    old = snapshot["current_A"]
    sources = [(key, row) for key, row in snapshot["recipe"]["sources"].items()
               if row["kind"] == "round" and old[key] != 0]
    lifts = mesh["lifts"]
    disks = [i for i, lift in enumerate(lifts) if lift["kind"] == "disk"]
    changed = []
    for (key, row), i in zip(sources, disks, strict=True):
        disk, annulus = lifts[i:i+2]
        ((z0, z1),) = row["intervals"]
        per_amp = row["turns"] * 1000 / (z1-z0)
        if (annulus["kind"] != "annulus" or annulus["ri"] != row["inner"]
                or annulus["ro"] != row["outer"] or disk["amp"] != annulus["amp"]
                or not isclose(disk["amp"], old[key] * per_amp, rel_tol=1e-12)):
            raise ValueError(f"Mesh lift does not match winding geometry: {key}")
        if key.split("/")[0] == lens:
            disk["amp"] = annulus["amp"] = current * per_amp
            old[key] = current
            changed.append(key)
    if not changed:
        raise ValueError(f"No meshed active round winding for {lens}")
    return changed


def seed_from_opposite(common, directory, opposite, prior, lens, current, baseline):
    """Only predict the initial potential; Newton still solves at the requested excitation."""
    import ngsolve as ng
    entry = load_profile(opposite / "field.json")
    source = opposite / "magnetic2-p2.sol"
    if (entry["lens"] != lens or entry["baseline_A"] != baseline
            or not isclose(entry["current_A"] - baseline, baseline - current, rel_tol=1e-10)
            or entry["reference_solution_sha256"] != prior["solution_sha256"]
            or entry["mesh_sha256"] != prior["mesh_sha256"] or common.sha(source) != entry["solution_sha256"]):
        raise ValueError("The opposite-current Newton seed belongs to different field inputs")
    mesh = ng.Mesh(str(directory / "mesh2.vol.gz"))
    space = ng.H1(mesh, order=2, dirichlet="exterior")
    reference, other = ng.GridFunction(space), ng.GridFunction(space)
    seed = directory / "magnetic2-p2.partial.sol"
    reference.Load(str(seed))
    other.Load(str(source))
    reference.vec.FV().NumPy()[:] += reference.vec.FV().NumPy() - other.vec.FV().NumPy()
    reference.Save(str(seed))
    print("Predicting the initial potential from the converged opposite-current point", flush=True)


def run(directory, lens, current, opposite):
    from gun_shield_field import startup
    common = startup(directory)
    point = load_profile(current_total_profile())
    base = current_total_profile().parent
    seed = base / "pole-piece-field.sol"
    prior = load_profile(base / "pole-piece-field.json")
    snapshot = load_profile(input_file(point, "geometry_recipe"))
    mesh = load_profile(input_file(point, "mesh_recipe"))
    excitation = load_profile(input_file(point, "excitation"))
    native = input_file(point, "mesh")
    if (prior["solution_sha256"] != common.sha(seed) or prior["mesh_sha256"] != common.sha(native)
            or prior["geometry_sha256"] != snapshot["geometry_sha256"]
            or mesh["input_sha256"] != point["assets"]["geometry_recipe"]["sha256"]
            or mesh["excitation_sha256"] != point["assets"]["excitation"]["sha256"]
            or snapshot["current_A"] != excitation["static_currents_A"]):
        raise ValueError("Reference mesh, initial potential and winding recipe differ")
    changed = set_lifts(mesh, snapshot, lens, current)
    excitation["static_currents_A"] = snapshot["current_A"]
    copyfile(native, directory / "mesh2.vol.gz")
    common.write("excitation.json", excitation)
    common.write("magnetic-input.json", snapshot)
    mesh["input_sha256"] = common.sha(directory / "magnetic-input.json")
    mesh["excitation_sha256"] = common.sha(directory / "excitation.json")
    common.write("mesh2.json", mesh)
    copyfile(seed, directory / "magnetic2-p2.partial.sol")
    common.write("magnetic2-p2.partial.json", dict(mesh_sha256=mesh["sha256"], order=2,
                 recipe_sha256=mesh["input_sha256"]))
    if opposite is not None:
        seed_from_opposite(common, directory, opposite, prior, lens, current, point["current_A"][changed[0]])
    from magnetic import solve
    print(f"Solving {lens} at {current:.10g} A ({', '.join(changed)})", flush=True)
    solve(2, 2, reuse_factor=True, inexact_newton=True, relative_tolerance=2e-10)
    from bore import build
    print("Exporting the three-dimensional gun and column transport fields", flush=True)
    build(2, 2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("lens")
    parser.add_argument("current", type=float)
    parser.add_argument("--opposite-field", type=Path)
    options = parser.parse_args()
    run(options.directory.resolve(), options.lens, options.current, options.opposite_field)
