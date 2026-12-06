"""Electrical constraints and material domains for the installed annular accelerator."""

import numpy as np
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path


def annulus_nodes(part, r, z):
    radial = (r >= part["inner_m"]) & (r <= part["outer_m"])
    axial = (z >= part["start_m"]) & (z <= part["stop_m"])
    return radial[:, None] & axial[None, :]


def install_boundaries(request, stack):
    rows = [row for row in request["rings"] if not row["key"].startswith("accelerator:") and row["key"] != "exit_anode"]
    insulators, isolated = [], []
    start = next(part["potential_rise_v"] for part in stack if part["role"] == "exit_anode")
    if not np.isfinite(start) or not 0 <= start < request["high_tension_v"]:
        raise ValueError("Accelerator divider start must lie between tip and final-anode ground")
    for part in stack:
        row = dict(key=part["region"], start_m=part["start_mm"]*1e-3, stop_m=part["stop_mm"]*1e-3,
                   inner_m=part["inner_radius_mm"]*1e-3, outer_m=part["outer_radius_mm"]*1e-3,
                   role=part["role"], material_key=part["material_key"])
        if part["role"] in ("voltage_ring", "divider_tube"):
            fraction = part["divider_fraction"]
            if not 0 <= fraction <= 1:
                raise ValueError("The divider fraction must be between zero and one")
            row["potential_rise_v"] = start + fraction*(request["high_tension_v"]-start)
            rows.append(row)
        elif part["role"] == "exit_anode":
            rows.append(dict(row, potential_rise_v=part["potential_rise_v"]))
        elif part["role"] == "floating_tube":
            isolated.append(dict(row, net_free_charge_C=0.0))
        elif part["role"] == "dielectric":
            insulators.append(dict(row, relative_permittivity=part["relative_permittivity"]))
        elif part["role"] == "grounded_tube":
            rows.append(dict(row, potential_rise_v=request["high_tension_v"]))
        else:
            raise ValueError("Unknown accelerator electrical role: " + part["role"])
    solids = rows + insulators + isolated
    # Contacts between ceramic and conductor surfaces are allowed. Independent
    # parts may not occupy the same volume; ignore historical liner step faces.
    for target in (r for r in solids if "role" in r):
        for other in solids:
            if other is target:
                continue
            radial = min(target["outer_m"], other["outer_m"]) - max(target["inner_m"], other["inner_m"])
            axial = min(target["stop_m"], other["stop_m"]) - max(target["start_m"], other["start_m"])
            if radial > 1e-13 and axial > 1e-13:
                raise ValueError(f"Overlapping physical regions: {target['key']}, {other['key']}")
    segmented = any(part["role"] == "divider_tube" for part in stack)
    request.update(rings=rows, floating_conductors=isolated, dielectrics=insulators, accelerator_stack=stack,
                   accelerator_field="installed_seven_external_rings_and_divider_sleeve_segments" if segmented
                   else "installed_seven_external_rings_and_sleeve")
    request["accelerator_voltage_start_reference"] = "exit_anode"
    request.setdefault("boundary_conditions", {}).update(floating="independent equipotential with zero net free charge",
                                            dielectric="continuous potential and normal electric displacement")
    old = {"No space charge, image charge, dielectric polarization or tunnelling-current prediction.",
           "No space charge, image charge, insulator or tunnelling-current calculation."}
    request["limitations"] = [line for line in request.get("limitations", []) if line not in old] + [
        "Seven external ring potentials use a nominal equal voltage divider; internal ring connections are unmeasured.",
        "Each sleeve segment is held at its ring's divider potential; the segment wiring is a simulator choice."
        if segmented else
        "The continuous isolated conducting sleeve has zero initial net free charge. Particle interception does not recharge it during this static trial.",
        "The spacer relative permittivity is nominal. Surface charge, emission space charge, tip image forces and tunnelling are omitted.",
    ]


def apply_installed_stack(request, accelerator, aperture=None):
    stack = getattr(accelerator, "_outer_annuli", ())
    if stack:
        records = [asdict(part) for part in stack]
        anode = next(row for row in records if row["role"] == "exit_anode")
        anode["potential_rise_v"] = float(accelerator.exit_anode_potential_kv)*1000.
        voltage_rings = [row for row in records if row["role"] == "voltage_ring"]
        for row, stage in zip(voltage_rings, accelerator.stages, strict=True):
            row["divider_fraction"] = float(stage.voltage_fraction)
        segments = [row for row in records if row["role"] == "divider_tube"]
        if segments:
            # Segment i is wired to ring i, so it follows that stage's divider fraction.
            for row, stage in zip(segments, accelerator.stages, strict=True):
                row["divider_fraction"] = float(stage.voltage_fraction)
        install_boundaries(request, records)
        if aperture is not None and aperture.enabled:
            if aperture.offset_x_mm != 0 or aperture.offset_y_mm != 0:
                raise ValueError("The inserted off-axis gun aperture requires a three-dimensional electric field")
            anode = next(row for row in request["rings"] if row.get("role") == "exit_anode")
            center = float(aperture.mechanical_center_from_tip_mm)
            half = .5*float(aperture.plate_thickness_mm)
            inner = float(aperture.effective_aperture_radius_mm)
            outer = .5*float(aperture.mechanical_outer_diameter_mm)
            if half <= 0 or not 0 < inner < outer:
                raise ValueError("Invalid installed gun aperture thickness or radius")
            request["rings"].append(dict(key="gun_aperture", start_m=(center-half)*.001,
                stop_m=(center+half)*.001, inner_m=inner*.001, outer_m=outer*.001,
                potential_rise_v=anode["potential_rise_v"]))
        if "implementation_sha256" in request:
            path = Path(__file__)
            request["implementation_sha256"][path.name] = sha256(path.read_bytes()).hexdigest()


def material_rows(request):
    return request.get("floating_conductors", []) + request.get("dielectrics", [])


def material_arguments(request, r, z):
    """Nodal metal groups and cell-wise permittivity on face-aligned meshes."""
    if not request.get("floating_conductors") and not request.get("dielectrics"):
        return {}
    floats = [annulus_nodes(row, r, z) for row in request["floating_conductors"]]
    epsilon_r = np.ones((len(r)-1, len(z)-1))
    for part in request["dielectrics"]:
        selected = annulus_nodes(part, .5*(r[1:]+r[:-1]), .5*(z[1:]+z[:-1]))
        if not np.any(selected):
            raise ValueError("Unresolved dielectric: " + part["key"])
        epsilon_r[selected] = part["relative_permittivity"]
    return dict(floating_conductors=floats, relative_permittivity=epsilon_r)
