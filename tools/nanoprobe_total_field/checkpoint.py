"""Publish a local, hash-checked total-field working point after a complete trace."""

from common import (
    BASE_PROFILE,
    DEFAULTS,
    excitation_file,
    OUT,
    REFINEMENT,
    ROOT,
    cpus,
    inputs,
    read,
    sha,
    write,
)
import os
import hashlib
import json
import sys
import tomllib
import numpy as np


def checkpoint(name, comparison):
    from installed_cad import installed_cad
    from native_model_limits import validate_installed_model
    from temsim.fem.profiles import fem_aperture_openings, linked_fem_definitions

    validate_installed_model()
    recipe, drives = inputs()
    wp_path = excitation_file()
    cad = installed_cad(recipe, read(OUT / "magnetic-input.json")["region_names"])
    if cad["additional_CAD_BH_or_soft_magnetic_regions"]:
        raise ValueError("Installed magnetic regions are missing from the FEM")
    qr = read(OUT / (name + ".json"))
    level = int(name.split("-")[0].removeprefix("magnetic"))
    mesh = read(OUT / f"mesh{level}.json")
    if qr["mesh_sha256"] != mesh["sha256"] or qr["solution_sha256"] != sha(
        OUT / (name + ".sol")
    ):
        raise ValueError("Unexpected native field or mesh")
    lifts = iter(mesh["lifts"][1:])
    for key, src in recipe["sources"].items():
        ni = drives[key] * src["turns"]
        if not ni and key not in mesh.get("winding_supports", ()):
            continue
        if src["kind"] == "round":
            ((z0, z1),) = src["intervals"]
            disk, ann = next(lifts), next(lifts)
            assert disk["kind"] == "disk" and ann["kind"] == "annulus"
            np.testing.assert_allclose(
                [disk["amp"], ann["amp"], ann["ri"], ann["ro"]],
                [
                    ni * 1000 / (z1 - z0),
                    ni * 1000 / (z1 - z0),
                    src["inner"],
                    src["outer"],
                ],
                rtol=1e-14,
            )
        else:
            for coil in src["coils"]:
                amp = (
                    ni
                    * 1000
                    * coil["current_sign"]
                    / (coil["radial_end_mm"] - coil["radial_start_mm"])
                )
                for side in (-1, 0, 1, 2, 3):
                    term = next(lifts)
                    assert term["kind"] == "rect" and term["side"] == side
                    np.testing.assert_allclose(
                        [
                            term["amp"],
                            term["z"],
                            term["w"] * 2,
                            term["h"] * 2,
                            term["W"] * 2,
                            term["H"] * 2,
                        ],
                        [
                            amp,
                            coil["center_z_mm"],
                            coil["window_width_mm"],
                            coil["window_height_mm"],
                            coil["outer_width_mm"],
                            coil["outer_height_mm"],
                        ],
                        rtol=1e-14,
                    )
    assert next(lifts, None) is None
    configs = ROOT / "configs"
    files = {
        "gun_manifest": configs / "instruments/gun/FEG.toml",
        "column_manifest": configs / "instruments/column/C3_ProbeCorrector.toml",
        "recording_manifest": configs
        / "instruments/project_and_recording_system/NoEnergyFilter.toml",
        "excitation": wp_path,
        "starting_refinement": REFINEMENT,
        "geometry_recipe": OUT / "magnetic-input.json",
        "original_source": OUT / "tip-source.npz",
        "source_profile": OUT / "tip-source.json",
        "electric_fem": OUT / "electrostatic.npz",
        "electrodes": OUT / "electrostatic.json",
        "mesh": OUT / (
            f"mesh{level}.vol.gz"
            if mesh.get("mesh_format") in {"netgen-local-bisection", "netgen-gun-shield"}
            else f"mesh{level}.msh"
        ),
        "mesh_recipe": OUT / f"mesh{level}.json",
        "solution": OUT / (name + ".sol"),
        "solution_receipt": OUT / (name + ".json"),
        "gun_table": OUT / (name + "-gun.npz"),
        "column_table": OUT / (name + "-column.npz"),
        "table_receipt": OUT / (name + "-bore.json"),
        "result": OUT / (name + "-result.json"),
    }
    # A module checksum alone cannot identify its shared tip or subassemblies.
    files.update(linked_fem_definitions(files))
    curves = {}

    for solid in recipe["solids"]:
        key = solid["material"]
        if key in curves:
            continue
        p = configs / "materials/magnetic" / (key + ".toml")
        files[key] = p
        with p.open("rb") as f:
            lib = tomllib.load(f)
        curve = solid["curve"]
        n = len(lib["b_t"])
        assert curve["source_sha256"] == lib["source_sha256"]
        assert all(curve[k][:n] == lib[k] for k in ("h_a_per_m", "b_t"))
        curve_hash = hashlib.sha256(json.dumps(curve, sort_keys=True).encode()).hexdigest()
        verified = read(BASE_PROFILE)["constitutive_curves"].get(key)
        if verified is not None:
            if (verified["sha256"] != curve_hash
                    or verified["datasheet_sha256"] != lib["source_sha256"]):
                raise ValueError(f"Material curve differs from the verified operating point: {key}")
        elif len(curve["b_t"]) != n or len(curve["h_a_per_m"]) != n:
            raise ValueError(f"Unverified extension of the material library B-H curve: {key}")
        curves[key] = dict(
            knots=len(curve["b_t"]),
            source=curve["source_block"],
            sha256=curve_hash,
            datasheet_sha256=lib["source_sha256"],
            above_table_volume_fraction=qr["constitutive_range"][key][
                "outside_table_fraction"
            ],
        )
    for key, suffix in [
        ("rays", "full-column.png"),
        ("centroid", "centroid.png"),
        ("specimen", "specimen.png"),
        ("specimen_data", "landings.npz"),
        ("loss_map", "loss-map.png"),
        ("losses", "intercepts.csv"),
        ("centroid_data", "centroid.csv"),
    ]:
        files[key] = OUT / (name + "-" + suffix)
    if name in comparison and len(comparison) > 1:
        comparison_file = OUT / "comparison.json"
        if set(read(comparison_file)["cases"]) != set(comparison):
            raise ValueError("Mesh comparison does not describe the selected solutions")
        files["comparison"] = comparison_file
        files["centroid_comparison"] = OUT / "centroid-comparison.png"
    files["field_sampling_check"] = OUT / (name + "-native-vs-bore.csv")
    files["gun_sampling_check"] = OUT / (name + "-gun-interpolation-check.json")
    bore = read(files["table_receipt"])
    edge = bore.get("hard_edge_lens") or {}
    if edge.get("decomposition") == "linear-winding-superposition-v1":
        files["winding_basis"] = OUT / (name + "-windings.npz")
        if sha(files["winding_basis"]) != edge["basis_sha256"]:
            raise ValueError("The winding basis does not belong to the completed field")
    section = OUT / (name + "-section.npz")
    if section.is_file():
        files["field_section"] = section
        files["field_section_receipt"] = section.with_suffix(".json")
    assert bore["gun_table_sha256"] == sha(files["gun_table"]) and bore[
        "column_table_sha256"
    ] == sha(files["column_table"])
    result = read(files["result"])
    if "ray_paths_sha256" in result:
        files["ray_paths"] = OUT / (name + "-ray-paths.npz")
        if sha(files["ray_paths"]) != result["ray_paths_sha256"]:
            raise ValueError("Numerical ray paths differ from the completed trace")
    electrodes = read(files["electrodes"])
    from magnetic_coordinates import exit_from_tip_mm

    handoff_mm = electrodes["request"]["domain"]["gun_exit_m"] * 1000
    with np.load(OUT / (name + "-tip.npz")) as tip, np.load(OUT / (name + "-trace.npz")) as column:
        interfaces = [exit_from_tip_mm(recipe), tip["z"][-1] * 1000,
                      column["grid"][0] * 1000, result.get("gun_exit_z_mm", handoff_mm)]
        if not np.allclose(interfaces, handoff_mm, atol=1e-8, rtol=0):
            raise ValueError("The fields and the two particle traces have different gun-to-column interfaces")
    accelerator = {}
    if electrodes["request"].get("accelerator_stack"):
        if sha(files["gun_manifest"]) != electrodes["request"]["implementation_sha256"]["FEG.toml"]:
            raise ValueError("The installed gun changed after solving the electrostatic field")
        with files["gun_manifest"].open("rb") as stream:
            installed_parts = {row["key"]: row for row in tomllib.load(stream)["parts"]}
        axis_csv = OUT / "electrostatic-axis.csv"
        if sha(axis_csv) != electrodes["axis_csv_sha256"]:
            raise ValueError("The on-axis voltage was produced by another electrode solve")
        files["gun_axis_potential"] = axis_csv
        files["accelerator_section"] = OUT / "accelerator-section-potential.png"
        gun_magnetics = OUT / "magnetic-gun-axis-reference.json"
        if gun_magnetics.is_file():
            measured = read(gun_magnetics)["cases"][f"new_level_{level}"]
            if measured["solution_sha256"] != qr["solution_sha256"] or measured["gun_table_sha256"] != bore["gun_table_sha256"]:
                raise ValueError("Gun field measurements belong to another magnetic solution")
            files["gun_axis_magnetic_comparison"] = gun_magnetics
        accelerator = dict(
            outer_rings=sum(row["role"] == "voltage_ring" for row in electrodes["request"]["accelerator_stack"]),
            high_tension_kV=electrodes["request"]["high_tension_v"] / 1000,
            installed_initial_source_uA=installed_parts["feg_tip"]["default_emission_current_na"] / 1000,
            isolated_conductors=electrodes["isolated_conductors"],
            gun_exit_kinetic_energy=result["gun_exit_kinetic_energy"],
        )
    source_metadata = {}
    if "source_sampling" in result:
        from trial import source

        source_profile, _ = source(OUT, paired=True)
        for key in ("source_sampling", "source_phase_current_sha256"):
            if result[key] != source_profile[key]:
                raise ValueError("The finished trace and paired emitter differ")
            source_metadata[key] = result[key]
        if "comparison" in files:
            expected = [result["source_sampling"], result["source_phase_current_sha256"]]
            if read(files["comparison"]).get("source_identity") != expected:
                raise ValueError("The mesh comparison and completed trace use different emissions")
    assert (
        result["emitted"] == 100000
        and result["field_sha256"] == qr["solution_sha256"] == bore["solution_sha256"]
        and result["electrode_request_sha256"]
        == read(files["electrodes"])["request_sha256"]
    )
    openings = fem_aperture_openings(electrodes["request"])
    excitation = read(wp_path)
    for key, value in openings.items():
        recorded = excitation.get(key.replace("_um", "_diameter_um"), value)
        if not np.isclose(recorded, value, rtol=0, atol=1e-10):
            raise ValueError(f"Solved foil opening differs from the selected excitation: {key}")
    manifest = dict(
        **source_metadata,
        format="nanoprobe-total-field-v1",
        case=name,
        source_count=100000,
        source_current_uA=result["emitted_nA"] / 1000,
        gun_exit_z_mm=handoff_mm,
        specimen_upper_surface_z_mm=result["sample_z_mm"],
        **openings,
        solution_sha256=qr["solution_sha256"],
        electrode_request_sha256=result["electrode_request_sha256"],
        finite_element_order=qr["order"],
        cells=mesh["cells"],
        refinement=DEFAULTS,
        electrostatic=dict(
            domain_end_mm=electrodes["request"]["domain"]["exit_m"] * 1000,
            model="Single axisymmetric curved-tip electrode FEM",
            grounded_foils=["C1", "C2", "C3"],
            vertices=electrodes["vertices"],
            relative_residual=electrodes["residual"],
            **accelerator,
        ),
        magnetostatic=f"Three-dimensional {qr.get('material_model', 'nonlinear_bh')} total field, "
                      "curl(T)=J, H=T-grad(u), div(B)=0",
        force_interpolation="Three-dimensional bore continuation; per-winding hard-edge tables" if edge else
                            "Three-dimensional current-free bore continuation",
        resource_limits=dict(
            logical_cpu_ids=cpus,
            logical_cpus_on_execution_host=os.cpu_count(),
            gpu_devices_used=0,
        ),
        current_A=drives,
        installed_geometry=cad,
        constitutive_curves=curves,
        qualification="Numerical diagnostic. Mesh sensitivity limits interpretation of transverse offsets and interceptions.",
        mesh_comparison=comparison,
        assets={},
    )
    if mesh.get("mesh_format") == "netgen-local-bisection":
        manifest["local_magnetic_refinement"] = {
            key: mesh[key]
            for key in ("parent_mesh_sha256", "mark_gun_mm", "mark_c1_mm")
        }
    for key, p in files.items():
        location = p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.resolve()
        entry = dict(path=location.as_posix(), sha256=sha(p))
        if p.suffix == ".toml":
            entry.update(
                normalize_lf=True,
                sha256=hashlib.sha256(
                    p.read_bytes().replace(b"\r\n", b"\n")
                ).hexdigest(),
            )
        manifest["assets"][key] = entry
    if mesh.get("mesh_id"):
        from temsim.fem.illumination_mesh import verify_inputs
        manifest["mesh_lock"] = verify_inputs(manifest)
    write("working-point.json", manifest)


if __name__ == "__main__":
    checkpoint(sys.argv[1], sys.argv[2:])
