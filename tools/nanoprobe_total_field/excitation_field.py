"""Re-excite any set of already-excited windings on the fixed Nanoprobe P2 mesh.

Unlike lens_scan_field.py, each winding (for example the upper and lower
objective packs, or a hexapole channel) takes its own current. Only windings
with a nonzero reference current have current-lift regions in the mesh, so
only those can be changed (a new value of zero is allowed).

    python excitation_field.py <new directory> currents.json

currents.json maps winding keys from magnetic-input.json to amperes.
"""

import argparse
import json
from math import isclose
from pathlib import Path
from shutil import copyfile

import native_paths  # noqa: F401  (puts src/ on the path)
from temsim.fem.profiles import current_total_profile, input_file, load_profile


def _amplitudes(key, row, current):
    """Lift amplitudes in the order mesh.py created them for this winding."""
    if row["kind"] == "round":
        ((z0, z1),) = row["intervals"]
        amp = current * row["turns"] * 1000 / (z1 - z0)
        return [("disk", amp), ("annulus", amp)]
    out = []
    for coil in row["coils"]:
        du = coil["radial_end_mm"] - coil["radial_start_mm"]
        amp = current * row["turns"] * coil["current_sign"] * 1000 / du
        out.extend([("rect", amp)] * 5)
    return out


def set_lifts(mesh, snapshot, currents):
    old = snapshot["current_A"]
    unknown = set(currents) - set(old)
    if unknown:
        raise ValueError(f"Unknown windings: {', '.join(sorted(unknown))}")
    inactive = [k for k in currents if old[k] == 0]
    if inactive:
        raise ValueError(f"Windings without mesh current lifts cannot be excited: {', '.join(inactive)}")
    lifts = mesh["lifts"]
    index = 1
    for key, row in snapshot["recipe"]["sources"].items():
        if old[key] == 0:
            continue
        expected = _amplitudes(key, row, old[key])
        block = lifts[index:index + len(expected)]
        if len(block) != len(expected) or any(
                lift["kind"] != kind or not isclose(lift["amp"], amp, rel_tol=1e-12, abs_tol=1e-9)
                for lift, (kind, amp) in zip(block, expected)):
            raise ValueError(f"Mesh lifts do not match the winding geometry of {key}")
        if key in currents:
            for lift, (_, amp) in zip(block, _amplitudes(key, row, currents[key])):
                lift["amp"] = amp
            old[key] = float(currents[key])
        index += len(expected)
    if index != len(lifts):
        raise ValueError("Unassigned mesh current lifts remain")


def _base_inputs(common, base):
    """A converged rebuild directory: its mesh, recipe, excitation and solution seed."""
    solution = load_profile(base / "magnetic2-p2.json")
    seed = base / "magnetic2-p2.sol"
    snapshot = load_profile(base / "magnetic-input.json")
    mesh = load_profile(base / "mesh2.json")
    excitation = load_profile(base / "excitation.json")
    native = base / "mesh2.vol.gz"
    if (solution["solution_sha256"] != common.sha(seed) or mesh["sha256"] != common.sha(native)
            or mesh["input_sha256"] != common.sha(base / "magnetic-input.json")
            or snapshot["current_A"] != excitation["static_currents_A"]):
        raise ValueError("The base directory's mesh, solution and winding recipe differ")
    return seed, dict(solution_sha256=solution["solution_sha256"]), snapshot, mesh, excitation, native


def run(directory, currents, base=None, cpu_list=None):
    from gun_shield_field import startup
    common = startup(directory, cpu_list)
    point = load_profile(current_total_profile())
    if base is not None:
        seed, prior, snapshot, mesh, excitation, native = _base_inputs(common, base)
    else:
        reference = current_total_profile().parent
        seed = reference / "pole-piece-field.sol"
        prior = load_profile(reference / "pole-piece-field.json")
        snapshot = load_profile(input_file(point, "geometry_recipe"))
        mesh = load_profile(input_file(point, "mesh_recipe"))
        excitation = load_profile(input_file(point, "excitation"))
        native = input_file(point, "mesh")
        if (prior["solution_sha256"] != common.sha(seed) or prior["mesh_sha256"] != common.sha(native)
                or prior["geometry_sha256"] != snapshot["geometry_sha256"]
                or snapshot["current_A"] != excitation["static_currents_A"]):
            raise ValueError("Reference mesh, initial potential and winding recipe differ")
    set_lifts(mesh, snapshot, currents)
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
    from magnetic import solve
    print("Solving with " + ", ".join(f"{k}={v:.10g} A" for k, v in currents.items()), flush=True)
    solve(2, 2, reuse_factor=True, inexact_newton=True, relative_tolerance=2e-10)
    from bore import build
    print("Exporting the three-dimensional gun and column transport fields", flush=True)
    build(2, 2)
    receipt = dict(currents_A=snapshot["current_A"], overrides_A=currents,
                   solution_sha256=common.sha(directory / "magnetic2-p2.sol"),
                   electrode_request_sha256=point["electrode_request_sha256"],
                   reference_solution_sha256=prior["solution_sha256"])
    (directory / "field.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("currents", type=Path)
    parser.add_argument("--base", type=Path, help="Converged rebuild directory to re-excite (mesh and Newton seed)")
    parser.add_argument("--cpu-list", help="Comma-separated logical CPUs for this solve")
    options = parser.parse_args()
    directory = options.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    run(directory, {k: float(v) for k, v in json.loads(options.currents.read_text()).items()},
        options.base.resolve() if options.base else None, options.cpu_list)
