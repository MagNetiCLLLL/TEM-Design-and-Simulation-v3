"""Source-module fits using the same local coordinate system as the CAD builders.

References document examples of hardware. They do not prescribe this instrument's
dimensions or resolve missing material grades. All distances are in millimetres.
"""

from itertools import pairwise
from math import hypot, isclose, isfinite

from temsim.extractor_geometry import ExtractorContour, FEI_EXTRACTOR_SOURCE
from temsim.gun_accelerator_geometry import SLEEVE_ROLES, accelerator_outer_annuli


STACK = "https://patents.google.com/patent/US9548182B2/en"
WIEN = "https://patents.google.com/patent/US6452169B1/en"
BLANKER = "https://patents.google.com/patent/US10361061B2/en"


def _result(key, check, detail, value=None, *, status="pass", source=None):
    row = dict(key=key, check=check, status=status, detail=detail)
    if value is not None:
        if not isfinite(value):
            raise ValueError("Non-finite mechanical result")
        row["value_mm"] = float(value)
    if source:
        row["source"] = source
    return row


def _span(part):
    a, b = part["local_start_z_mm"], part["local_end_z_mm"]
    if not (isfinite(a) and isfinite(b) and a < b):
        raise ValueError("Invalid source component extent")
    return a, b


def _gap(rows, left, right):
    clearance = _span(rows[right])[0] - _span(rows[left])[1]
    yield _result(right, "source_gap_after_" + left, f"Axial envelope gap after {left}.", clearance,
                  status="review" if clearance <= 1.e-9 else "pass")


def _rear(rows):
    from temsim.gun_rear_geometry import rear_part_dimensions
    from temsim.optics.electron_gun.tip_assembly import model_from_part, validate_tip_part

    tip = rows["feg_tip"]
    validate_tip_part(tip)
    model = model_from_part(tip)
    if model is None:
        raise ValueError("Missing tip geometry")
    shank = model.geometry
    apex = tip["local_end_z_mm"]
    for key in ("feg_emitter_enclosure", "feg_rear_insulator", "feg_cathode_holder"):
        if key not in rows:
            continue
        a, b, ri, ro = rear_part_dimensions(rows[key])
        if a < tip["local_start_z_mm"] or b >= apex:
            yield _result(key, "rear_axial_fit", "Seat extends outside the tip shank.", status="error")
            continue
        # The tip is tapered. Use the upstream radius for clearance and
        # the downstream radius for guaranteed contact over a finite collar.
        upstream, downstream = (float(shank.radius_m((z-apex)*.001))*1000 for z in (a, b))
        if key == "feg_cathode_holder":
            contact = downstream - ri
            yield _result(key, "shank_contact",
                          "Minimum radial engagement. The electrical contact model has overlapping "
                          "metal volumes. Define a conformal seat before treating them as separate parts.",
                          contact, status="review" if contact > 0 and upstream < ro else "error")
        else:
            yield _result(key, "shank_clearance", "Minimum radial clearance to the curved shank.",
                          ri-upstream, status="pass" if ri > upstream else "error")
        if key == "feg_emitter_enclosure":
            yield _result(key, "tip_protrusion", "Apex protrusion past the enclosure face.",
                          apex-b, source=FEI_EXTRACTOR_SOURCE)


def _extractor(rows):
    key = "feg_extractor"
    part = rows[key]
    contour = ExtractorContour.from_part(part)
    distance = contour.aperture_plane_mm - rows["feg_tip"]["local_end_z_mm"]
    aligned = isclose(contour.aperture_plane_mm, part["optical_reference_local_z_mm"], abs_tol=1.e-9)
    yield _result(key, "extractor_floor", "Tip to extractor throat. The reference plane must follow "
                  "the recess floor.", distance, source=FEI_EXTRACTOR_SOURCE,
                  status="pass" if aligned and distance > 0 else "error")
    yield _result(key, "extractor_web", "Metal thickness after the counterbore.",
                  contour.aperture_web_thickness_mm, source=FEI_EXTRACTOR_SOURCE)


def _accelerator(part):
    key = part["key"]
    start, stop = _span(part)
    z = part["stage_centers_z_mm"]
    if len(z) < 2 or not all(isfinite(c) for c in z) or not start < z[0] < z[-1] < stop:
        raise ValueError("Invalid accelerator stage centres")
    pitch = min(b-a for a, b in pairwise(z))
    if pitch <= 0:
        raise ValueError("Accelerator stage centres must increase")
    if "electrode_thickness_mm" not in part:
        yield _result(key, "ring_pitch_only", f"{len(z)} stage centres. Electrode thickness and grade "
                      "are missing. CAD represents one envelope. Ring clearance cannot be inferred "
                      "from the centre pitch.", pitch, source=STACK, status="review")
        return
    thickness = part["electrode_thickness_mm"]
    if (not 0 < thickness < pitch or z[0]-thickness/2 < start or z[-1]+thickness/2 > stop):
        raise ValueError("Accelerator ring thickness exceeds stage pitch or axial seat")
    yield _result(key, "ring_separation", f"Minimum space between faces of {len(z)} annular electrodes.",
                  pitch-thickness, source=STACK)
    annuli = accelerator_outer_annuli(part)
    if not annuli:
        yield _result(key, "interstage_material", "Ring thickness is specified. Interstage insulator "
                      "radial dimensions are reconstructed and the material grade is unspecified.",
                      source=STACK, status="review")
        return
    # Resolve material assignments, actual segmented faces and insulators via the CAD authority.
    tubes = [a for a in annuli if a.role in SLEEVE_ROLES]
    rings = [a for a in annuli if a.role == "voltage_ring"]
    ceramics = [a for a in annuli if a.role == "dielectric"]
    throat = min(annuli, key=lambda a: a.inner_radius_mm)
    yield _result(key, "stack_minimum_id",
                  f"Minimum open diameter at {throat.region}. Nominal tube bore is "
                  f"{part['bore_diameter_mm']:g} mm. Keep the local restriction in clearance checks.",
                  2*throat.inner_radius_mm)
    yield _result(key, "sleeve_ring_clearance",
                  f"Radial envelope clearance from {len(tubes)} {tubes[0].material_key} sleeve "
                  f"section(s) to divider rings. {len(ceramics)} {ceramics[0].material_key} spacers. "
                  "Radial support and contact hardware are not modelled.",
                  min(r.inner_radius_mm for r in rings)-max(s.outer_radius_mm for s in tubes),
                  status="review")
    if len(tubes) > 1:
        yield _result(key, "sleeve_gap", "Minimum axial separation of adjacent sleeve segments.",
                      min(b.start_mm-a.stop_mm for a, b in pairwise(tubes)))


def _monochromator(rows):
    key = "feg_monochromator_slit"
    slit = rows[key]
    host = rows["feg_c1_aperture"]
    a, b = _span(slit)
    lo, hi = _span(host)
    margin = min(a-lo, hi-b, (host["outer_diameter_mm"]-slit["outer_diameter_mm"])/2)
    aligned = (slit.get("parent_key") == host["key"]
               and isclose(slit["local_center_z_mm"], host["local_center_z_mm"], abs_tol=1.e-9)
               and _span(rows["feg_accelerator"])[1] < a)
    yield _result(key, "slit_seat", "Smallest nominal margin inside the downstream C1 host envelope. "
                  "Co-located blade and aperture selection require a separate travel check.",
                  margin, status="review" if aligned and margin >= 0 else "error", source=WIEN)
    wien = rows["feg_monochromator_wien"]
    a, b = _span(wien)
    spare = b-a-wien["active_length_mm"]
    yield _result(wien["key"], "wien_axial_reserve", "Total axial reserve outside the active region. "
                  "The housing envelope does not specify internal electrodes, poles or material grades.",
                  spare, status="review" if 0 <= spare < b-a else "error", source=WIEN)


def _anode_seat(rows):
    key = "thermionic_anode_aperture"
    part, stack = rows[key], rows["thermionic_accelerator"]
    a, b = _span(part)
    lo, hi = _span(stack)
    inside = (part.get("parent_key") == stack["key"] and lo <= a < b <= hi
              and 0 < part["outer_diameter_mm"] <= stack["outer_diameter_mm"])
    # This aperture is a child of the stack. Test the nearest electrode
    # faces rather than reporting its entire parent as a collision.
    distance = min(max(a-center, center-b) for center in stack["stage_centers_z_mm"])
    if "electrode_thickness_mm" not in stack:
        yield _result(key, "anode_centre_distance", "Distance from the aperture envelope to the "
                      "nearest electrode centre. Actual face clearance requires the electrode thickness.",
                      distance, status="review" if inside and distance > 0 else "error")
    else:
        room = distance - stack["electrode_thickness_mm"]/2
        yield _result(key, "anode_stage_clearance", "Aperture envelope to nearest electrode face.",
                      room, status="pass" if inside and room > 0 else "error")


def _coils(part, rows):
    from temsim.cad.gun_stigmator import SUPPORT_SOURCE, gun_stigmator_dimensions
    from temsim.transverse_winding import transverse_winding_definition

    key = part["key"]
    if key.endswith("_stigmator"):
        dims = gun_stigmator_dimensions(part)
        if dims:
            corner = hypot(dims["pocket_outer_mm"], dims["pocket_half_width_mm"])
            yield _result(key, "stigmator_wall", "Minimum radial carrier wall outside the coil pocket "
                          "corner. Eight slotted seats are an adaptation of the cited support.",
                          dims["outer_radius_mm"] - corner, source=SUPPORT_SOURCE)
    winding = transverse_winding_definition(part, rows)
    if winding and winding["detailed_cad"]:
        gap = min(pack["minimum_gap_mm"] for pack in winding["packing"])
        yield _result(key, "source_turn_gap",
                      f"Nominal minimum gap between insulated turns in {winding['coil_count']} coils, "
                      f"{winding['turn_count_per_coil']} turns each. No lead or bend allowance.",
                      gap, status="pass" if gap > 0 else "review")


def _blanker(rows, geometry):
    from temsim.cad.auxiliary import auxiliary_solids

    key = "nanopulser_deflector"
    plate = rows[key]
    foil = rows["nanopulser_aperture"]
    gap = plate["plate_gap_mm"]
    a, b = _span(plate)
    c, d = _span(foil)
    envelope = (0 <= a < b < c < d <= geometry["length_mm"]
                and isclose(b-a, plate["plate_length_mm"], abs_tol=1.e-9)
                and isclose(d-c, foil["plate_thickness_mm"], abs_tol=1.e-9))
    yield _result(key, "blanker_drift", "Plate exit to limiting aperture entrance.", c-b,
                  source=BLANKER, status="pass" if envelope else "error")
    hole = foil["bore_diameter_mm"]
    matched = (0 < hole < foil["mechanical_outer_diameter_mm"]
               and isclose(hole, 2*foil["aperture_radius_mm"], abs_tol=1.e-9)
               and isclose(plate["mechanical_clear_bore_diameter_mm"], gap, abs_tol=1.e-9))
    yield _result(foil["key"], "blanker_opening", "Physical limiting aperture diameter. Its vacuum "
                  "drift diameter is a different quantity.", hole, status="pass" if matched else "error")
    solids = auxiliary_solids(plate, rows)
    dims = solids[0].parameters
    width, thickness = dims["plate_width_mm"], dims["plate_thickness_mm"]
    room = plate["mechanical_outer_diameter_mm"]/2 - hypot(gap/2+thickness, width/2)
    yield _result(key, "plate_corner_clearance", f"Radial clearance at the plate corner. "
                  f"CAD reconstructs {width:.3f} mm width and {thickness:g} mm thickness. "
                  "Plate grade, mounts and insulators remain unspecified.", room,
                  status="review" if room > 0 else "error")


def check_source(variant: str, rows: dict[str, dict], geometry: dict) -> list[dict]:
    """Audit resolved parts without changing source settings or suppressing independent checks."""
    if variant not in ("FEG", "FEG_Mono", "Thermionic", "ElectrostaticBeamBlanker"):
        return []
    results = []

    def run(key, check, fn, *args):
        try:
            results.extend(fn(*args))
        except (KeyError, TypeError, ValueError, IndexError, OverflowError) as exc:
            results.append(_result(key, check, f"Invalid or missing source definition: {exc}", status="error"))

    if variant == "ElectrostaticBeamBlanker":
        run("nanopulser_deflector", "blanker_geometry", _blanker, rows, geometry)
        return results
    if variant == "Thermionic":
        prefix = "thermionic_"
        sequence = ["cathode", "wehnelt", "gun_lens"]
        run("thermionic_anode_aperture", "anode_geometry", _anode_seat, rows)
    else:
        prefix = "feg_"
        sequence = ["tip", "extractor", "electrostatic_lens", "dpa_aperture"]
        run("feg_tip", "shank_geometry", _rear, rows)
        run("feg_extractor", "counterbore_geometry", _extractor, rows)
        if variant == "FEG_Mono":
            sequence.append("monochromator_wien")
            run("feg_monochromator_slit", "monochromator_geometry", _monochromator, rows)
    sequence.extend(["accelerator", "deflector", "stigmator", "c1_aperture"])
    for left, right in pairwise(sequence):
        run(prefix+right, "source_gap_after_" + prefix+left, _gap, rows, prefix+left, prefix+right)
    for key in (prefix+"deflector", prefix+"stigmator"):
        if key in rows:
            run(key, "source_coil_geometry", _coils, rows[key], rows)
    key = prefix+"accelerator"
    if key in rows:
        run(key, "accelerator_geometry", _accelerator, rows[key])
    return results
