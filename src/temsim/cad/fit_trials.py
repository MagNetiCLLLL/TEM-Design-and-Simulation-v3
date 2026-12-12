"""Compare trial C3 seats and installed objective access against their original sections."""

from dataclasses import replace
from math import isclose

from temsim.cad.catalog import part_solids
from temsim.cad.geometry import SolidSpec, annulus, revolve
from temsim.cad.round_lenses import round_lens_solids
from temsim.cad.round_winding import round_winding_envelope
from temsim.cad.section_step import section_volume_mm3
from temsim.part_materials import material_for_region


def holder_checks(rows, support):
    """Cold nominal dimensions. The common grid OD applies to all mesh options."""
    holder = rows["sample_holder"]
    stage = rows["sample_stage"]
    diameter = support["outer_diameter_mm"]
    active = diameter - .002 * support["rim_width_um"]
    opening = holder["holder_tip_opening_diameter_mm"]
    checks = []
    for key, name, value, detail in (
        ("sample_holder", "grid_seat", (holder["holder_tip_seat_diameter_mm"]-diameter)/2,
         "Grid-to-seat radial clearance. No retainer, tilt or thermal allowance."),
        ("sample_holder", "open_mesh", (opening-active)/2, "Radial clearance beyond nominal mesh region."),
        ("sample_holder", "grid_support", (diameter-opening)/2, "Rim bearing width over the tip opening."),
        ("sample_holder", "seat_floor", holder["holder_tip_thickness_mm"]-holder["holder_tip_seat_depth_mm"],
         "Material remaining beneath the grid seat."),
        ("sample_holder", "grid_depth", holder["holder_tip_seat_depth_mm"]-.001*support["foil_thickness_um"],
         "Seat depth above the support foil. Specimen and retainer excluded."),
        ("sample_stage", "stage_housing", (stage["housing_side_port_diameter_mm"]-stage["stage_port_outer_diameter_mm"])/2,
         "Radial clearance for the stage port through the objective housing."),
        ("sample_stage", "shaft_bore", (stage["stage_port_inner_diameter_mm"]-holder["holder_shaft_diameter_mm"])/2,
         "Nominal shaft clearance inside the transverse port."),
    ):
        checks.append(dict(key=key, check=name, value_mm=round(value, 9), detail=detail,
                           status="pass" if value > 1e-9 else "error" if value < -1e-9 else "review"))
    return checks


def _magnetic(spec, row):
    law = material_for_region(row, spec.region)
    return replace(spec, material=law["material_key"]) if law else spec


def _ring(spec):
    shape = spec.shape
    if shape["kind"] != "revolve":
        raise ValueError("Expected an axisymmetric ring")
    points = shape["section_zr_mm"]
    z, r = zip(*points)
    if len(points) != 4 or len(set(r)) != 2 or len(set(z)) != 2:
        raise ValueError("The seat needs a rectangular ring section")
    return min(z), max(z), min(r), max(r)


def _pocket(plate, hardware, allowance):
    start, stop, ri, ro = _ring(plate)
    layers = sorted(_ring(s) for s in hardware if s.region.startswith(plate.region + "_"))
    (a, b, inner, outer), (c, d, inner2, outer2) = layers
    if (allowance <= 0 or not isclose(b, c, rel_tol=0., abs_tol=1e-9)
            or (inner, outer) != (inner2, outer2) or not ri < inner-allowance < outer+allowance < ro):
        raise ValueError("C3 seat must retain both annular lands and contiguous layers")
    if plate.region == "upper" and start < a and d == stop:
        back, face, floor = start, stop, a
    elif plate.region == "lower" and start == a and d < stop:
        back, face, floor = stop, start, d
    else:
        raise ValueError("C3 counterbore must open onto the winding and retain an iron web")
    i, o = inner-allowance, outer+allowance
    section = [(back, ri), (back, ro), (face, ro), (face, o), (floor, o),
               (floor, i), (face, i), (face, ri)]
    return replace(plate, shape=revolve(section), status="engineering_reconstruction_not_oem",
                   note="Annular recess opens onto the winding. Iron is removed only in the trial.")


def c3_trial(rows, *, allowance=.10):
    """Use the winding envelope and the actual two copper and two insulator sections."""
    prefix = "condenser_lens_3_"
    def group(label):
        part = rows[prefix+label]
        return tuple(_magnetic(s, part) for s in part_solids(part, rows))
    plates = group("end_plates")
    housing = part_solids(rows[prefix+"housing"], rows)
    coil = rows[prefix+"excitation_coil"]
    bounds = round_winding_envelope(coil, rows)
    (a, b), = bounds["intervals_mm"]
    pack = SolidSpec(coil["key"], "pack", coil["material_class"],
                     annulus(a, b, bounds["inner_diameter_mm"]/2, bounds["outer_diameter_mm"]/2),
                     note="Unchanged insulated winding envelope.")
    retained = (*housing, *group("yoke"), *group("upper_pole"), *group("lower_pole"), pack)
    revised = tuple(_pocket(p, housing, allowance) for p in plates)
    parameters = dict(radial_allowance_mm=allowance,
                      removed_iron_mm3=sum(section_volume_mm3(a)-section_volume_mm3(b)
                                           for a, b in zip(plates, revised)))
    return (*retained, *plates), (*retained, *revised), parameters


def holder_trial(rows):
    """Compare the original solid ring with the physical bridge from the catalog."""
    stage, holder = rows["sample_stage"], rows["sample_holder"]
    bridge = rows["objective_yoke_bridge"]
    if stage["local_center_z_mm"] != holder["local_center_z_mm"] or holder["holder_retraction_mm"]:
        raise ValueError("Check the inserted holder at the stage datum")
    iron, = round_lens_solids(bridge, rows)
    iron = _magnetic(iron, bridge)
    start, end, inner, outer = _ring(iron)
    z = stage["local_center_z_mm"]
    radius = stage["housing_side_port_diameter_mm"]/2
    shaft = holder["holder_shaft_diameter_mm"]/2
    if not (0 < shaft < radius < min(z-start, end-z) and
            holder["holder_shaft_start_x_mm"] < inner < outer < stage["stage_port_end_x_mm"] and
            holder["holder_shaft_end_x_mm"] > outer):
        raise ValueError("The holder port does not clear the bridge")
    installed, = part_solids(bridge, rows)
    corrected = _magnetic(installed, bridge)
    retained = tuple(_magnetic(s, rows[k]) if k in {"objective_lens_yoke", "objective_upper_pole",
                                                    "objective_lower_pole"} else s
                     for k in ("sample_stage", "sample_holder", "objective_lens_housing",
                               "objective_lens_yoke", "objective_upper_pole", "objective_lower_pole")
                     for s in part_solids(rows[k], rows))
    return (*retained, iron), (*retained, corrected), dict(
        port_diameter_mm=2*radius, shaft_clearance_mm=radius-shaft, axis_z_mm=z)


def export_trials(rows, destination):
    """Record baseline clashes, then independently verify the revised STEP solids."""
    from temsim.cad.assembly_step import export_assembly, find_overlaps
    from temsim.cad.c3_spreaders import c3_spreader_trial
    results = {}
    for name, build, disposition in (
        ("C3-seats", c3_trial, "Candidate only. The C3 annular recess alters the return section."),
        ("C3-spreaders", c3_spreader_trial, "Candidate only. Split copper heat spreaders preserve the iron. Heat extraction is unverified."),
        ("Objective-access", holder_trial, "Installed mechanical CAD. Hard-Edge retains the uncut ring."),
    ):
        before, after, info = build(rows)
        existing = find_overlaps(before)
        receipt = export_assembly(after, destination / (name+".step"))
        results[name] = dict(existing=existing, changes=info, step=receipt, disposition=disposition)
    return results
