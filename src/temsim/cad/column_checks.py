"""Nominal column interfaces, using local millimetres and CAD material intervals.

The overlap sweep covers coaxial, straight-sided annuli including pockets.
Multipoles, detectors, holders and the vacuum tube require separate checks.
A positive fit is geometric only. No tolerance or OEM grade is inferred.
"""

from itertools import combinations, pairwise
import math

from temsim.cad.vacuum_tube import PROFILE, SLOT_KEYS, validate_material_tube_geometry
from temsim.component_representation import non_material_role
from temsim.deflector_support_geometry import full_material_axial_extent, full_material_radial_extent
from temsim.probe_hexapole_geometry import is_probe_hexapole, probe_hexapole_dimensions


_RING_PROFILES = {"magnetic_lens_yoke", "magnetic_lens_housing",
                  "magnetic_excitation_coil", "objective_electronics_sleeve"}
_EPS = 1.e-8


def _rectangles(solid):
    """Split one orthogonal section at all axial steps without filling recesses."""
    if solid.shape.get("kind") != "revolve":
        return
    points = solid.shape["section_zr_mm"]
    edges = list(pairwise(points + points[:1]))
    if any(a != b and u != v for (a, u), (b, v) in edges):
        return
    for lo, hi in pairwise(sorted({z for z, _ in points})):
        mid = (lo + hi) / 2
        radii = sorted(u for (a, u), (b, _) in edges if min(a, b) < mid < max(a, b))
        for inner, outer in zip(radii[::2], radii[1::2], strict=True):
            yield lo, hi, inner, outer


def annulus_interferences(solids):
    """Report each disjoint overlap cell. Shared seating faces have zero volume."""
    records = [(s, *cell) for s in solids for cell in _rectangles(s)]
    violations = []
    for left, right in combinations(records, 2):
        a, z1, z2, r1, r2 = left
        b, z3, z4, r3, r4 = right
        start, stop = max(z1, z3), min(z2, z4)
        inner, outer = max(r1, r3), min(r2, r4)
        if stop-start <= _EPS or outer-inner <= _EPS:
            continue
        if b.key.endswith("_end_plates"):
            a, b = b, a
        volume = math.pi * (outer**2-inner**2) * (stop-start)
        violations.append(dict(key=a.key, check="annulus_interference", status="error",
                               value_mm=round(stop-start, 9), volume_mm3=volume,
                               detail=f"{a.region} intersects {b.key}/{b.region} at local "
                                      f"z = {start:g} to {stop:g} mm, r = {inner:g} to {outer:g} mm. "
                                      f"Shared volume {volume:.6f} mm³."))
    return violations


def _tube_od(profile, start, stop):
    """Maximum OD over only the actual overlap, including all internal turning points."""
    diameters = []
    for (a, u), (b, v) in pairwise(profile):
        lo, hi = max(start, a), min(stop, b)
        if hi - lo > _EPS:
            diameters.extend(u + (v-u)*(z-a)/(b-a) for z in (lo, hi))
    return max(diameters, default=None)


def _record(key, code, status, detail, value=None):
    result = dict(key=key, check=code, status=status, detail=detail)
    if value is not None:
        result["value_mm"] = round(value, 9)
    return result


def _gap(key, code, margin, description, *, allow_contact=False):
    if not math.isfinite(margin):
        raise ValueError(f"Non-finite dimension in {description}")
    if abs(margin) <= _EPS:
        margin = 0.
    status = "error" if margin < 0 else "pass" if margin or allow_contact else "review"
    return _record(key, code, status, f"{description} = {margin:.6g} mm.", margin)


def _match(key, code, actual, target, description):
    status = "pass" if abs(actual-target) <= _EPS else "error"
    return _record(key, code, status,
                   f"{description} = {actual:.6g} mm. Declared {target:.6g} mm.", actual)


def _lens(key, lens, rows):
    coil, yoke, housing = (rows[key+suffix] for suffix in ("_excitation_coil", "_yoke", "_housing"))
    outer, inner = "mechanical_outer_diameter_mm", "mechanical_inner_diameter_mm"
    yield _gap(coil["key"], "winding_to_yoke", (yoke[inner]-coil[outer])/2, "Radial space outside winding")
    yield _gap(yoke["key"], "yoke_to_housing", (housing[inner]-yoke[outer])/2, "Radial space outside yoke")
    yield _match(housing["key"], "housing_diameter", housing[outer], lens[outer], "Lens housing OD")
    if "mechanical_coil_radial_thickness_mm" in lens:
        yield _match(coil["key"], "winding_build", (coil[outer]-coil[inner])/2,
                     lens["mechanical_coil_radial_thickness_mm"], "Winding envelope radial build")
    if key in {"condenser_lens_1", "condenser_lens_2"}:
        return  # They have one common pole gap.
    prefix = "objective" if key == "objective_lens" else key
    high, low = rows[prefix+"_upper_pole"], rows[prefix+"_lower_pole"]
    gap = low["local_start_z_mm"] - high["local_end_z_mm"]
    declared = lens["s_twin_pole_gap_mm"] if key == "objective_lens" else lens["pole_gap_mm"]
    if gap <= 0 or declared <= 0:
        raise ValueError("Facing pole pieces need a positive gap")
    yield _match(key, "pole_face_gap", gap, declared, "Pole-face separation")


def _sleeve(row, rows):
    from temsim.cad.objective_sleeves import validate_sleeve

    validate_sleeve(row, rows)
    for key in row["sleeve_component_keys"]:
        child = rows[key]
        radial = (row["mechanical_inner_diameter_mm"] - child["mechanical_outer_diameter_mm"]) / 2
        axial = min(child["local_start_z_mm"]-row["local_start_z_mm"],
                    row["local_end_z_mm"]-child["local_end_z_mm"])
        yield _gap(key, "electronics_sleeve_radial", radial, f"Radial clearance inside {row['key']}")
        yield _gap(key, "electronics_sleeve_axial", axial, f"Minimum end coverage by {row['key']}",
                   allow_contact=True)
    if "unspecified" in row["material_class"]:
        yield _record(row["key"], "sleeve_material", "review",
                      "Insulating polymer grade, outgassing and thermal expansion are unspecified.")


def _specimen(rows):
    upper, lower = rows["objective_upper_pole"], rows["objective_lower_pole"]
    sample, aperture = rows["sample"], rows["objective_aperture"]
    yield _gap("sample", "sample_upper_gap", sample["local_start_z_mm"]-upper["local_end_z_mm"],
               "Untilted specimen to upper pole, excluding holder")
    yield _gap("sample", "sample_aperture_gap", aperture["local_start_z_mm"]-sample["local_end_z_mm"],
               "Untilted specimen to objective aperture allocation, excluding holder")
    yield _gap("objective_aperture", "aperture_lower_gap", lower["local_start_z_mm"]-aperture["local_end_z_mm"],
               "Objective aperture allocation to lower pole")
    yield _record("objective_aperture", "holder_sweep", "review",
                  "Check the configured holder, insertion rod and tilt sweep separately from the axial allocation.")


def _eds(row, rows):
    from temsim.cad.detectors import eds_head_geometry, validate_detector_material_geometry

    validate_detector_material_geometry(row, rows)
    head = eds_head_geometry(row, rows)
    yield _match(row["key"], "eds_sample_plane", head["sample_z_mm"],
                 rows["sample"]["local_center_z_mm"], "EDS sample datum")
    stack = row["mechanical_sensor_thickness_mm"] + row["mechanical_support_thickness_mm"]
    depth = head["housing_length_mm"] - row["mechanical_back_wall_mm"] - stack
    yield _gap(row["key"], "eds_depth", depth, "Remaining schematic head depth behind sensor and support")
    yield _record(row["key"], "eds_head_placement", "review",
                  "Head position is schematic. It cannot establish access, physical pole clearance or solid angle.")

def _liner_interface(row, rows, profile):
    key = row["key"]
    start, stop = row["local_start_z_mm"], row["local_end_z_mm"]
    if row.get("mechanical_profile") == "deflector_coil_insert":
        start, stop = full_material_axial_extent(row)
        ri, ro = full_material_radial_extent(row)
        parent = rows.get(row.get("parent_key"))
        if parent and is_probe_hexapole(parent):
            host = probe_hexapole_dimensions(parent)
            yield _gap(key, "insert_pole_clearance", host["inner_radius_mm"]-ro,
                       f"Supported steering insert to {parent['key']} tips, radial")
            yield _gap(key, "insert_axial_coverage", min(start-host["start_mm"], host["end_mm"]-stop),
                       "Axial margin for steering insert inside host", allow_contact=True)
        elif parent and parent["key"].startswith("image_hp"):
            yield _gap(key, "insert_axial_coverage",
                       min(start-parent["local_start_z_mm"], parent["local_end_z_mm"]-stop),
                       "Axial margin for steering insert inside host", allow_contact=True)
            yield _record(key, "saddle_clocking", "review",
                          "The saddle bands surround the pole shoes. Pin and winding angle clearance needs a 3D check.")
    elif is_probe_hexapole(row):
        ri = probe_hexapole_dimensions(row)["inner_radius_mm"]
    elif row.get("mechanical_profile") == "magnetic_pole_piece":
        ri = row["mechanical_bore_diameter_mm"]/2
    elif "mechanical_clear_bore_diameter_mm" in row:
        ri = row["mechanical_clear_bore_diameter_mm"]/2
    else:
        return
    od = _tube_od(profile, start, stop)
    if od is not None:
        yield _gap(key, "liner_fit", ri-od/2, f"Radial margin over maximum local liner OD {od:g} mm")


def _aperture(row, rows, geometry):
    from temsim.cad.aperture_support import validate_aperture_support

    key = row["key"]
    yield _gap(key, "aperture_opening", row["mechanical_bore_diameter_mm"]/2-row["maximum_radius_mm"],
               "Radius reserve at maximum aperture setting", allow_contact=True)
    if "unverified" in row.get("aperture_plate_material", ""):
        yield _record(key, "aperture_material", "review",
                      "Platinum foil identification is provisional. Composition and grade need confirmation.")
    if key.startswith("condenser_aperture_"):
        if key not in geometry[SLOT_KEYS]:
            raise ValueError("Missing aperture entry slot through the continuous liner")
        d = validate_aperture_support(row, rows, geometry)
        if d:
            reserve = d["plate_half_width_mm"] - row["maximum_radius_mm"]
            yield _gap(key, "strip_edge", reserve, "Strip side margin at centred maximum opening")
            head = d["screw_center_y_mm"] - d["screw_head_diameter_mm"]/2
            local_od = _tube_od(geometry[PROFILE], row["local_start_z_mm"], row["local_end_z_mm"])
            yield _gap(key, "aperture_mount_clearance", min(d["rod_start_y_mm"], head)-local_od/2,
                       "Minimum rod or screw offset from liner at maximum local OD")
        else:
            yield _record(key, "aperture_mount", "review", "No native screw and support dimensions to audit.")


def _interfaces(key, row, rows, geometry, profile):
    kind = row.get("mechanical_profile")
    if kind == "magnetic_lens_assembly":
        yield from _lens(key, row, rows)
    elif kind == "objective_electronics_sleeve":
        yield from _sleeve(row, rows)
    elif kind == "transverse_eds_detector_array":
        yield from _eds(row, rows)
    elif key == "sample":
        yield from _specimen(rows)
    elif row.get("aperture_plate_form") == "perforated_strip":
        yield from _aperture(row, rows, geometry)
    elif kind == "c1_c2_pole_piece_cartridge":
        if "unresolved" in row.get("material_class", ""):
            yield _record(key, "carrier_material", "review",
                          "Mixed carrier material unresolved. Do not treat the whole cartridge as homogeneous iron.")
    else:
        yield from _liner_interface(row, rows, profile)
    if "pole_root_sleeve_depth_mm" in row:
        from temsim.cad.multipoles import pole_root_sleeve_solids

        collars = pole_root_sleeve_solids(row)
        if len(collars) != 6:
            raise ValueError("The six hexapole pins require six collars")
        regions = row.get("material_regions", {})
        missing = [k for k in ("pole_pins", "pole_root_sleeves", "return_yoke") if k not in regions]
        if missing:
            yield _record(key, "hexapole_material", "review",
                          "Separate grade assignments absent for " + ", ".join(missing) +
                          ". Check actual alloy independently of any model fallback.")


def check_column(variant: str, rows: dict[str, dict], geometry: dict) -> list[dict]:
    """Check one resolved column without placing or modifying any hardware."""
    from temsim.cad.catalog import part_solids

    checks, rings = [], []
    profile = geometry.get(PROFILE, ())
    upper = "objective_upper_pole"
    try:
        validate_material_tube_geometry(list(rows.values()), geometry)
        if profile:
            bore = geometry["c1_c2_objective_vacuum_tube_inner_diameter_mm"]
            thinnest = min((od-bore)/2 for z, od in profile)
            checks.append(_gap(upper, "liner_wall", thinnest, "Minimum continuous liner wall before slot cuts"))
            checks.append(_match(upper, "liner_joint_od", profile[-1][1],
                                 rows[upper]["pole_vacuum_connector_outer_diameter_mm"], "Terminal OD at butt joint"))
            checks.append(_match(upper, "liner_joint_station", profile[-1][0],
                                 rows[upper]["local_start_z_mm"], "Terminal axial station"))
            if "unverified" in geometry.get("c1_c2_objective_vacuum_tube_seal_material", ""):
                checks.append(_record(upper, "joint_seal", "review",
                                      "Seal material attribution is unverified. Check grade, seat and compression."))
        else:
            checks.append(_record(upper, "liner_profile", "review", f"{variant} has no material OD profile."))
    except (KeyError, TypeError, ValueError) as exc:
        checks.append(_record(upper, "liner_profile", "error", str(exc)))

    for key, row in rows.items():
        if non_material_role(row):
            continue
        if row.get("model_3d"):
            checks.append(_record(key, "edited_part", "review", "Check the edited and posed CAD separately."))
            continue
        try:
            if row.get("mechanical_profile") in _RING_PROFILES:
                rings.extend(part_solids(row, rows))
            checks.extend(_interfaces(key, row, rows, geometry, profile))
        except (KeyError, TypeError, ValueError) as exc:
            checks.append(_record(key, "column_interface", "error", str(exc)))
    return checks + annulus_interferences(rings)
