"""Build a separate +1 A C2 response for a zero-current linear FEM working point.

Run with a new work directory. After verification, copy the two c2-unit-field
files beside the selected magnetic-input.json. The original FEM solution and
the zero-current trajectory archive are unchanged.
"""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

import native_paths  # noqa: F401
from temsim.fem.profiles import default_fem_profile, input_file, load_profile, validate_active_fem_profile
from temsim.fem.lens_scan_fields import C2_RESPONSE, c2_reference


def isolated_excitation(profile):
    excitation = load_profile(input_file(profile, "excitation"))
    currents = excitation["static_currents_A"]
    selected = [key for key in currents if key.split("/")[0] == "condenser_lens_2"]
    if len(selected) != 1 or currents != profile["current_A"] or currents[selected[0]] != 0:
        raise ValueError("Expected a single C2 winding at zero current")
    excitation["static_currents_A"] = {key: float(key in selected) for key in currents}
    return selected[0], excitation


def geometry(snapshot):
    # Refreshing the gun geometry can reorder sleeves without moving a solid.
    recipe = snapshot["recipe"]
    return snapshot["region_names"], dict(recipe, solids=sorted(recipe["solids"], key=lambda s: s["name"]))


def axial_diagnostic(profile, z, native, lo, hi, clipped):
    """Report pre-window C2 Bz and the cosine of the two transported axial responses."""
    import numpy as np
    z_mm = z * 1000
    peak = int(np.argmax(abs(native)))
    out = dict(native_c2_peak_mm=float(z_mm[peak]), native_c2_peak_T_per_A=float(native[peak]),
               native_c2_T_per_A_at_mm={str(plane): float(np.interp(plane, z_mm, native))
                                        for plane in (500, 550, 650, 765) if z_mm[0] <= plane <= z_mm[-1]})
    edge = validate_active_fem_profile(profile)["hard_edge_lens"]
    c1 = np.zeros_like(z)
    c2 = np.zeros_like(z)
    c2[lo:hi] = clipped
    with np.load(input_file(profile, "winding_basis")) as basis:
        for key, row in edge["contributions"].items():
            if key.split("/")[0] == "condenser_lens_1" and "column" in row:
                col = row["column"]
                c1[col["start"]:col["stop"]] += basis[col["key"]][:, 0, 0, 2] / row["current_a"]
    if np.any(c1) and np.any(c2):
        out.update(transport_c1_peak_mm=float(z_mm[np.argmax(abs(c1))]),
                   transport_c2_peak_mm=float(z_mm[np.argmax(abs(c2))]),
                   transport_c1_c2_cosine=float((c1 @ c2) / (np.linalg.norm(c1) * np.linalg.norm(c2))))
    return out


def export(directory, profile, winding, excitation, *, diagnostics_only=False):
    os.environ["TEMSIM_NANOPROBE_FEM_OUTPUT"] = str(directory)
    from common import DEFAULTS, inputs, sha
    from bore import hard_edge_lens, round_lens_symmetry, sample_column
    from magnetic import setup
    from scipy.constants import mu_0
    from temsim.physics.hard_edge_lens import window_mask, windowed_field
    import numpy as np

    name = profile["case"]
    if name != "magnetic2-p2" or load_profile(directory / "excitation.json") != excitation:
        raise ValueError("Expected a P2 solution with only C2 at +1 A")
    recipe, drives = inputs()
    snapshot = load_profile(input_file(profile, "geometry_recipe"))
    if geometry(snapshot) != geometry(load_profile(directory / "magnetic-input.json")):
        raise ValueError("The reference and C2 magnetic circuits differ")
    mesh = load_profile(directory / "mesh2.json")
    solved = load_profile(directory / (name + ".json"))
    reference = load_profile(input_file(profile, "solution_receipt"))
    if (mesh["remaining_L3_target_flags"] != 0
            or mesh["input_sha256"] != sha(directory / "magnetic-input.json")
            or mesh["excitation_sha256"] != sha(directory / "excitation.json")
            or solved["mesh_sha256"] != mesh["sha256"] or mesh["sha256"] != sha(directory / "mesh2.vol.gz")
            or solved["solution_sha256"] != sha(directory / (name + ".sol"))
            or solved["material_model"] != "linear"
            or any(solved[key] != reference[key] for key in (
                "order", "material_model", "linear_relative_permeability", "region_relative_permeability"))
            or not 0 <= solved["relative_residual"] < profile["refinement"]["magnetic"]["relative_residual"]):
        raise ValueError("Incompatible C2 mesh, material law or solution")
    edge = hard_edge_lens(recipe, drives, DEFAULTS["hard_edge"])
    original = validate_active_fem_profile(profile)["hard_edge_lens"]
    if (not edge or [w["source"] for w in edge["windows"]] != [winding]
            or edge["windowing"] != "divergence-free-vector-potential-v1"
            or any(edge[key] != original[key] for key in (
                "decomposition", "windowing", "shield_planes_from_tip_mm", "edge_smoothing_mm", "residual_fraction"))):
        raise ValueError("Incompatible C2 hard-edge field")
    # The isolated solution is already the per-ampere component. Use the
    # production sampling, symmetry and vector-potential windowing routines.
    native, _, u, h, _, mu, _, _, metadata = setup(2, 2)
    u.Load(str(directory / (name + ".sol")))
    cfg = DEFAULTS["bore"]
    z, r, azimuth, values, _ = sample_column(native, u, mu_0 * mu * h, metadata, recipe, cfg, {}, None)
    args = edge["windows"], edge["shield_planes_from_tip_mm"], edge["edge_smoothing_mm"]
    weights = window_mask(z, *args)
    with np.load(input_file(profile, "gun_table")) as gun:
        if (np.any(window_mask(gun["z_m"], *args))
                or np.any(weights[z < profile["gun_exit_z_mm"] * .001 + .02])):
            raise ValueError("The unit-current winding may not overlap the gun handoff")
    with np.load(input_file(profile, "column_table")) as active:
        np.testing.assert_array_equal(active["z_m"], z)
        np.testing.assert_array_equal(active["radii_m"], r)
        if active["polar_field_T"].shape != values.shape:
            raise ValueError("The C2 response does not match the reference transport grid")
    symmetry = round_lens_symmetry(recipe, drives, cfg)
    if symmetry is not None:
        values = symmetry(z, azimuth, values)
    lo, hi, field = windowed_field(values, z, r, azimuth, weights)
    if not np.isfinite(field).all() or not np.any(field):
        raise ValueError("The C2 transport response is empty or invalid")
    diagnostic = axial_diagnostic(profile, z, values[:, 0, 0, 2], lo, hi, field[:, 0, 0, 2])
    print(json.dumps(diagnostic, indent=2, allow_nan=False))
    if diagnostics_only:
        with np.load(directory / "c2-unit-field.npz") as basis:
            np.testing.assert_allclose(field, basis["column"], rtol=1e-10, atol=1e-14)
        return
    row = dict(current_a=1., column=dict(key="column", start=lo, stop=hi))
    target = directory / "c2-unit-field.npz"
    with target.open("xb") as dest:
        np.savez_compressed(dest, column=field)
    receipt = dict(schema=C2_RESPONSE, reference=c2_reference(profile), winding=winding,
                   mesh_sha256=mesh["sha256"], solution_sha256=solved["solution_sha256"],
                   relative_residual=solved["relative_residual"], basis_sha256=sha(target),
                   cells=mesh["cells"], dofs=solved["dofs"], order=solved["order"],
                   window=edge["windows"][0], contribution=row, axial_diagnostic=diagnostic,
                   qualification="Independent conforming C2 mesh on the same magnetic geometry and transport grid. "
                                 "Native mesh convergence has not been established.")
    with (directory / "c2-unit-field.json").open("x", encoding="utf-8") as out:
        json.dump(receipt, out, indent=2, allow_nan=False)
        out.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--export-only", action="store_true", help="Verify and package an existing isolated solve")
    parser.add_argument("--diagnostics-only", action="store_true",
                        help="Check a previous export and print C1/C2 axial diagnostics without solving")
    args = parser.parse_args()
    path = args.profile.resolve()
    profile = load_profile(path)
    validate_active_fem_profile(profile)
    winding, excitation = isolated_excitation(profile)
    directory = args.directory.resolve()
    if not args.export_only and not args.diagnostics_only:
        directory.mkdir(parents=True, exist_ok=False)
        with (directory / "excitation.json").open("x", encoding="utf-8") as out:
            json.dump(excitation, out, indent=2, allow_nan=False)
            out.write("\n")
        worker = Path(__file__).resolve().parent
        env = dict(os.environ, TEMSIM_NANOPROBE_FEM_PROFILE=str(path), TEMSIM_NANOPROBE_FEM_OUTPUT=str(directory))
        subprocess.run([sys.executable, str(worker / "gun_shield_field.py"), "--output", str(directory),
                        "--level", "2", "--stage", "mesh"], env=env, check=True)
        subprocess.run([sys.executable, str(worker / "magnetic.py"), "2", "2"], env=env, check=True)
    export(directory, profile, winding, excitation, diagnostics_only=args.diagnostics_only)


if __name__ == "__main__":
    main()
