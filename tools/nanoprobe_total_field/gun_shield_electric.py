"""Joint tip-to-column electrostatics for the installed FEG accelerator stack."""

from pathlib import Path
from shutil import copyfile

import numpy as np

from temsim.physics.gun_accelerator_boundaries import material_arguments
from temsim.gun_rear_geometry import rear_electrode_request
from temsim.fem.profiles import input_file
from temsim.optics.electron_gun import FieldEmissionGun
from temsim.physics.closed_gun_field import closed_field_request
from temsim.physics.axisymmetric_cut_field import AxisymmetricCutField
from temsim.physics.continuous_curvature_conductor import ContinuousCurvatureConductor
from temsim.physics.continuous_gun_field import _boundary_arrays
from temsim.physics.planar_gun_field import request_digest


def install_current_electrodes(request, gun=None, gun_lens_voltage_kv=None):
    """Reuse only the stored curvature and numerical grid, with the live gun circuits.

    ``gun_lens_voltage_kv`` is the FEM-own gun-lens excitation (kV from the tip). It
    replaces the shared manifest default so the methods keep independent excitations.
    """
    if gun is None:
        gun = FieldEmissionGun()
        foil, = [row for row in request["rings"] if row["key"] == "C1_aperture"]
        gun.c1_aperture.radius_mm = foil["inner_m"] * 1000.
    if gun_lens_voltage_kv is not None:
        if gun.electrostatic_lens.voltage_reference != "tip":
            raise ValueError("The FEM gun-lens excitation is defined relative to the tip")
        gun.electrostatic_lens.voltage_kv = float(gun_lens_voltage_kv)
    gun.c1_aperture.validate()
    source_exit = request["domain"]["gun_exit_m"]
    gun_exit = gun.exit_plane_z_mm * .001
    shift = gun_exit - source_exit
    request["domain"]["gun_exit_m"] = gun_exit
    request["domain"]["exit_m"] += shift
    end_mm = request["domain"]["exit_m"] * 1000.
    current = closed_field_request(gun, exit_extension_mm=end_mm-gun.exit_plane_z_mm)
    geometry = ContinuousCurvatureConductor(**request["cathode_geometry"]).validate()
    rear = rear_electrode_request(gun, geometry, continuous_cathode=True)
    foils = [dict(row, potential_rise_v=current["high_tension_v"]) for row in request["rings"]
             if row["key"] in {"C1_aperture", "condenser_aperture_2", "condenser_aperture_3"}]
    for foil in foils:
        foil_shift = shift
        if foil["key"] == "C1_aperture":
            aperture = gun.c1_aperture
            foil["inner_m"] = aperture.radius_mm * .001
            centre = aperture.mechanical_center_from_tip_mm * .001
            half_thickness = aperture.plate_thickness_mm * .0005
            foil["start_m"] = centre - half_thickness
            foil["stop_m"] = centre + half_thickness
            wall = next(w for w in current["grounded_liner"]
                        if w["start_m"] <= foil["start_m"] and foil["stop_m"] <= w["stop_m"])
            foil["outer_m"] = wall["inner_m"]
            continue
        if abs(foil_shift) > 1e-14:
            foil["start_m"] += foil_shift
            foil["stop_m"] += foil_shift
            wall = next(w for w in current["grounded_liner"]
                        if w["start_m"] <= foil["start_m"] and foil["stop_m"] <= w["stop_m"])
            foil["outer_m"] = wall["inner_m"]
    for key in ("rings", "high_tension_v", "extraction_v", "accelerator_voltage_start_reference",
                "grounded_liner", "ground_assignment", "accelerator_stack", "accelerator_field",
                "floating_conductors", "dielectrics"):
        request[key] = current[key]
    request["rear_gun"] = rear
    request["rings"] = current["rings"] + rear["rings"] + foils
    # The curved source and back boundary remain the original cathode model.
    request["boundary_conditions"].update({key:current["boundary_conditions"][key] for key in ("floating","dielectric","exit")})
    request["limitations"] = [line for line in request["limitations"] if "dielectric polarization" not in line]
    request["limitations"] += [
        "The seven external rings use a nominal equal divider; the OEM connections are unmeasured.",
        "The floating sleeve has zero initial net charge. Accumulated intercepted current and surface charging are omitted."
        if current["floating_conductors"] else
        "Each sleeve segment is held at its ring's divider potential. Intercepted current and surface charging are omitted.",
        "The spacer permittivity is nominal. Space charge, tip image forces and tunnelling are omitted.",
    ]
    request["reference_case"].update(lens_bias_V=next(row["potential_rise_v"] for row in current["rings"]
                                                    if row["key"]=="electrostatic_lens"),
        accelerator_start_V=next(row["potential_rise_v"] for row in current["rings"] if row.get("role")=="exit_anode"))
    return geometry


def stack_mesh(request, r, z, extend_axis):
    rows = [a for a in request["rings"] if "role" in a] + request["floating_conductors"] + request["dielectrics"]
    # Rebuild on the same tip and column grid. Add each new material interface
    # and subdivisions on both sides to resolve penetration through the ends.
    radial = [row[k] for row in request["rings"] for k in ("inner_m", "outer_m")]
    axial = [row[k] for row in request["rings"] for k in ("start_m", "stop_m")]
    for row in rows:
        for face in (row["inner_m"], row["outer_m"]):
            radial.extend(face + .0005*np.arange(-4, 5))
        for face in (row["start_m"], row["stop_m"]):
            axial.extend(face + .0005*np.arange(-4, 5))
    return extend_axis(r, radial), extend_axis(z, axial)


def save_profile(common, request, receipt):
    point = common.read(common.BASE_PROFILE)
    profile = common.read(input_file(point, "source_profile"))
    src, dst = input_file(point, "original_source"), common.OUT / "tip-source.npz"
    stops = [row for row in request["rings"] if row["start_m"] <= request["domain"]["gun_exit_m"]]
    stops += request["floating_conductors"] + request["dielectrics"]
    stops += installed_unpowered_stops(request, FieldEmissionGun())
    bore = min(row["inner_m"] for row in stops)
    profile.update(gun_stops=stops, minimum_ring_bore_m=bore, electric_request_sha256=receipt["request_sha256"])
    profile["gun_exit_m"] = request["domain"]["gun_exit_m"]
    if common.sha(src) != profile["source_file_sha256"]:
        raise ValueError("Unexpected physical tip source")
    if src.resolve() != dst.resolve():
        copyfile(src, dst)
    common.write("tip-source.json", profile)


def installed_unpowered_stops(request, gun):
    stops = []
    for key, body in (("gun_deflector_bore", gun.deflector), ("gun_stigmator_bore", gun.stigmator)):
        centre = body.mechanical_center_from_tip_mm
        half = body.mechanical_length_mm / 2
        stops.append(dict(key=key, start_m=(centre-half)*.001, stop_m=(centre+half)*.001,
                          inner_m=body.mechanical_clear_bore_diameter_mm*.0005,
                          outer_m=body.mechanical_outer_diameter_mm*.0005, potential_rise_v=0.0))
    wall = request["grounded_liner"][0]
    stops.append(dict(key="outside_outlet_entrance", start_m=wall["start_m"], stop_m=wall["start_m"],
                      inner_m=wall["outer_m"], outer_m=gun.accelerator.mechanical_outer_diameter_mm*.0005))
    return stops


def installed_axes_and_request(electric, gun=None, *, opening_edits=None, gun_lens_voltage_kv=None):
    """Fit the numerical seed grid to the installed stack and retain column-local pitch."""
    request, r, z = electric.base_request_and_axes(opening_edits)
    seed_exit = request["domain"]["gun_exit_m"]
    geometry = install_current_electrodes(request, gun, gun_lens_voltage_kv)
    shift = request["domain"]["gun_exit_m"] - seed_exit
    if shift:
        # Tip and first external electrode stay in place. Beyond the old exit
        # the entire grid translates rigidly; actual interfaces are reinserted below.
        first = next(w["stop_m"] for w in request["rings"] if w.get("role") == "voltage_ring")
        if request["domain"]["gun_exit_m"] <= first:
            raise ValueError("Gun exit must follow the first accelerator electrode")
        z = z + shift * np.clip((z - first) / (seed_exit - first), 0., 1.)
    r, z = stack_mesh(request, r, z, electric.extend_axis)
    from temsim.fem.illumination_mesh import check_axes, fixed_rebuild
    if fixed_rebuild(electric.BASE_PROFILE):
        check_axes(r, z)
    return request, r, z, geometry


def run(common, electric, c1_aperture_diameter_um=None, *, opening_edits=None):
    import temsim

    if c1_aperture_diameter_um is not None:
        opening_edits = dict(opening_edits or {}, c1_aperture_um=c1_aperture_diameter_um)
    from temsim.fem.profiles import fem_gun_lens_voltage_kv
    lens_kv = fem_gun_lens_voltage_kv(excitation=common.read(common.excitation_file()))
    request, r, z, geometry = installed_axes_and_request(electric, opening_edits=opening_edits,
                                                         gun_lens_voltage_kv=lens_kv)
    request["gun_lens_voltage_kv"] = lens_kv
    from temsim.physics.uniform_accelerator import (accelerator_mode, apply_uniform_accelerator,
                                                    hold_accelerator_at_anode, uniform_window)
    mode = accelerator_mode(common.DEFAULTS["electrostatic"])
    window = None
    if mode == "uniform":
        # Pure acceleration: solve the gun-lens region with a field-free accelerator, then
        # replace everything downstream of the exit anode by the linear potential.
        held = hold_accelerator_at_anode(request)
        window = uniform_window(request)
        request["accelerator_field_model"] = dict(mode="uniform", held_at_exit_anode_potential=held, **window)
    else:
        request["accelerator_field_model"] = dict(mode="fem")
    filenames = list(request["implementation_sha256"])
    package = Path(temsim.__file__).resolve().parent
    files = {p.name:p for p in package.rglob("*.py") if p.name in filenames}
    files.update({p.name:p for p in [Path(__file__), Path(electric.__file__),
                  package / "gun_accelerator_geometry.py",
                  package / "gun_rear_geometry.py",
                  package / "physics/gun_accelerator_boundaries.py",
                  common.ROOT / "configs/instruments/gun/FEG.toml"]})
    missing = set(filenames) - files.keys()
    if missing:
        raise ValueError("Missing operative electrode model files: " + ", ".join(sorted(missing)))
    request["implementation_sha256"] = {key:common.sha(path) for key, path in sorted(files.items())}
    request["numerics"]["external_stack_face_refinement_pitch_mm"] = .5
    maximum = common.DEFAULTS["electrostatic"]["maximum_vertices"]
    request["numerics"]["base_tip_mesh_maximum_vertices"] = request["numerics"]["maximum_vertices"]
    request["numerics"]["maximum_vertices"] = maximum
    if len(r)*len(z) > maximum:
        raise ValueError("Extended complete electrode mesh exceeds its vertex budget")
    fixed, values = _boundary_arrays(request, r, z, geometry)
    materials = material_arguments(request, r, z)
    floats = materials["floating_conductors"]
    print("Solving the installed gun electrodes, dielectric and isolated metal on", (len(r),len(z)), flush=True)
    from temsim.fem.illumination_mesh import check_electrodes, check_gun_triangles, fixed_rebuild
    locked = fixed_rebuild(common.BASE_PROFILE)
    if locked:
        check_electrodes(fixed, materials)
    fem = AxisymmetricCutField(r,z,fixed,values,geometry=geometry,**materials,
                               mesh_check=check_gun_triangles if locked else None,
                               tolerance=common.DEFAULTS["electrostatic"]["relative_residual"])
    if fem.vertex_count > maximum:
        raise ValueError("Complete electrode mesh including curved-tip cut vertices exceeds its budget")
    dirichlet_error = float(abs(fem.nodal_voltage[fixed]-values[fixed]).max())
    gun_exit = request["domain"]["gun_exit_m"]
    axial = np.linspace(0, gun_exit, 1 + round(gun_exit / .0005))
    phi, field = fem.interpolate(np.column_stack((np.zeros(len(axial)), np.zeros(len(axial)), axial)))
    if window is not None:
        if np.any(fem.cut_cells[:, fem.z[:-1] >= window["start_m"] - 1e-12]):
            raise ValueError("The uniform accelerator would overwrite curved-conductor cut cells")
        fem.nodal_voltage = apply_uniform_accelerator(fem.z, fem.nodal_voltage.reshape(len(fem.r), len(fem.z)),
                                                      window).reshape(fem.nodal_voltage.shape)
        downstream = axial >= window["start_m"] - 1e-12
        from temsim.physics.uniform_accelerator import uniform_potential
        phi = np.where(downstream, uniform_potential(axial, window), phi)
        field = np.array(field, copy=True)
        field[downstream] = 0.0
        field[downstream & (axial <= window["stop_m"]), 2] = -window["gradient_v_per_m"]
    out = common.OUT / "electrostatic.npz"
    temp = out.with_suffix(".tmp.npz")
    electric.save_transport_field(temp, request, fem)
    temp.replace(out)
    np.savetxt(common.OUT / "electrostatic-axis.csv", np.column_stack((axial*1000,phi,field[:,2])),
               header="z_from_tip_mm,potential_relative_to_tip_V,Ez_V_per_m",delimiter=",",comments="")
    conductors = []
    for i, part in enumerate(request["floating_conductors"]):
        net = fem.floating_net_charges_c[i]
        absolute = fem.floating_absolute_nodal_charges_c[i]
        spread = float(np.ptp(fem.nodal_voltage[floats[i]]))
        if abs(net) > 1e-7*absolute or spread != 0:
            raise ValueError("The isolated metal did not satisfy its equipotential and charge constraints")
        conductors.append(dict(key=part["key"],potential_relative_to_tip_V=fem.floating_voltages_v[i],
                               net_free_charge_C=net, sum_absolute_nodal_charges_C=absolute, voltage_spread_V=spread))
    receipt = dict(request=request,request_sha256=request_digest(request),file_sha256=common.sha(out),
                   vertices=fem.vertex_count,elements=fem.element_count,residual=fem.residual,
                   dirichlet_error_V=dirichlet_error,
                   isolated_conductors=conductors,axis_csv_sha256=common.sha(common.OUT / "electrostatic-axis.csv"))
    common.write("electrostatic.json",receipt)
    save_profile(common, request, receipt)
    print("Verified electrode field, contact solids and unchanged physical source",receipt["request_sha256"],flush=True)
