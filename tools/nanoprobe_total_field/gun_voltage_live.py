"""Voltage-only electrostatic solve for a newly launched FEM workbench trace."""
from pathlib import Path

import numpy as np

from common import DEFAULTS, read, sha
from electric import save_transport_field
from temsim.fem.profiles import fem_gun_lens_voltage_kv, input_file, validate_gun_handoff
from temsim.physics.axisymmetric_cut_field import AxisymmetricCutField
from temsim.physics.continuous_curvature_conductor import ContinuousCurvatureConductor
from temsim.physics.continuous_gun_field import _boundary_arrays
from temsim.physics.gun_accelerator_boundaries import material_arguments
from temsim.physics.planar_gun_field import request_digest
from temsim.physics.uniform_accelerator import apply_uniform_accelerator, uniform_window


def set_gun_voltage(point, directory, manifest, voltage_kv):
    """Solve on the installed grid. Keep the source law, magnetic inputs and apertures fixed."""
    from fresh import _asset, _write, write_tip_source

    voltage_kv = fem_gun_lens_voltage_kv({"gun_lens_voltage_kv": voltage_kv})
    excitation = read(input_file(point, "excitation"))
    if excitation.get("gun_lens_voltage_kv") != voltage_kv:
        raise ValueError("The requested gun voltage differs from this launch's excitation")
    installed = read(manifest)
    base_sha = point["electrode_request_sha256"]
    original = read(input_file(point, "electrodes"))
    request = original["request"]
    if (base_sha != installed["electrode_request_sha256"] or original["request_sha256"] != base_sha
            or request_digest(request) != base_sha or original["file_sha256"] != point["assets"]["electric_fem"]["sha256"]):
        raise ValueError("The installed electrostatic grid and electrode request differ")
    # The fresh worker already has CPU affinity and memory admission from common.
    # Reuse only the physical mesh axes, never the previous nodal potentials.
    with np.load(input_file(point, "electric_fem"), allow_pickle=False) as grid:
        if str(grid["sha"]) != base_sha:
            raise ValueError("Unexpected electrode mesh identity")
        r, z = grid["r"], grid["z"]
    settings = DEFAULTS["electrostatic"]
    maximum = settings["maximum_vertices"]
    if len(r)*len(z) > maximum:
        raise ValueError("Installed electrode mesh exceeds the configured vertex budget")
    if request.get("floating_conductors") or any(
            ring.get("voltage_reference") == "gun_lens" for ring in request["rings"]):
        raise ValueError("Coupled or floating gun electrodes require the full instrument rebuild")
    lens, = (ring for ring in request["rings"] if ring["key"] == "electrostatic_lens")
    baseline_v = lens["potential_rise_v"]
    if not np.isclose(baseline_v, request["gun_lens_voltage_kv"]*1000., rtol=0., atol=1.e-9):
        raise ValueError("Gun lens requires the tip-referenced voltage convention")
    lens["potential_rise_v"] = request["reference_case"]["lens_bias_V"] = voltage_kv*1000.
    request["gun_lens_voltage_kv"] = voltage_kv
    request["implementation_sha256"][Path(__file__).name] = sha(Path(__file__))
    geometry = ContinuousCurvatureConductor(**request["cathode_geometry"]).validate()
    fixed, values = _boundary_arrays(request, r, z, geometry)
    print(f"Fresh FEM | Solving gun voltage {baseline_v:g} -> {voltage_kv*1000.:g} V from tip "
          f"on {len(r)} x {len(z)} nodes", flush=True)
    fem = AxisymmetricCutField(r, z, fixed, values, geometry=geometry,
                               tolerance=settings["relative_residual"], **material_arguments(request, r, z))
    if fem.vertex_count > maximum or fem.vertex_count != original["vertices"]:
        raise ValueError("The voltage-only solve changed the installed electrode mesh")
    error = float(np.max(abs(fem.nodal_voltage[fixed]-values[fixed])))
    if error > 1.e-8:
        raise ValueError("The gun-lens solve missed a fixed electrode potential")
    # In the installed pure-acceleration mode the divider and sleeve are held
    # at the exit-anode voltage during the solve, exactly as in gun_shield_electric.
    model = request["accelerator_field_model"]
    if model["mode"] == "uniform":
        window = uniform_window(request)
        if (any(model[k] != v for k, v in window.items())
                or np.any(fem.cut_cells[:, fem.z[:-1] >= window["start_m"]-1.e-12])):
            raise ValueError("Inconsistent uniform accelerator boundary")
        fem.nodal_voltage = apply_uniform_accelerator(fem.z, fem.nodal_voltage, window)
    elif model["mode"] != "fem":
        raise ValueError("Unknown installed accelerator model")

    file = directory / "electrostatic.npz"
    with file.open("xb") as stream:
        save_transport_field(stream, request, fem)
    assets = point["assets"]
    assets["electric_fem"] = _asset(file)
    digest = request_digest(request)
    receipt = dict(request=request, request_sha256=digest, file_sha256=assets["electric_fem"]["sha256"],
                   vertices=fem.vertex_count, elements=fem.element_count, residual=float(fem.residual),
                   dirichlet_error_V=error, isolated_conductors=[], base_electrode_request_sha256=base_sha)
    assets["electrodes"] = _write(directory / "electrostatic.json", receipt)
    point["electrode_request_sha256"] = digest
    point["electrostatic"].pop("gun_exit_kinetic_energy", None)
    point["electrostatic"].update(relative_residual=receipt["residual"], vertices=fem.vertex_count,
                                  gun_lens_voltage_kv=voltage_kv)
    validate_gun_handoff(point)
    write_tip_source(point, directory, request)
