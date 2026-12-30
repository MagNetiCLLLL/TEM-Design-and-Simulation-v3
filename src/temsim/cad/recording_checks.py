"""Read-only fit checks for the projector, detector chamber and post-column filter.

The straight section is measured in module z. Filter parts use their own path
coordinates and their housing lengths, never their zero-length z placeholders.
"""
from math import isclose, isfinite, sqrt

from temsim.cad.recording_planes import validate_detector_footprint
from temsim.magnetic_circuits import radial_profile_mm
from temsim.projector_iron import validate_projector_iron


_STACK = ("diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")
_CHAMBER = "post_projector_detector_chamber"
_DPA = "projection_chamber_dpa_aperture"
_PRISM = "energy_filter_tapered_prism"
_TOL = 1e-9
_BEND = "https://patents.google.com/patent/US10431420B2/en"
_SLIT = "https://patents.google.com/patent/US9966219B2/en"


def _result(key, name, status, detail, value=None, *, source=None):
    item = dict(key=key, check=name, status=status, detail=detail)
    if value is not None:
        if not isfinite(value):
            raise ValueError(f"{key}: non-finite {name}")
        item["value_mm"] = float(value)
    if source:
        item["source"] = source
    return item


def _clearance(key, name, margin, detail, *, source=None):
    status = "error" if margin < -_TOL else "review" if margin <= _TOL else "pass"
    if status == "review":
        detail += " Nominal contact. Confirm the seat or allow for fit tolerances."
    return _result(key, name, status, detail, margin, source=source)


def _positive(part, field):
    value = part[field]
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"{part.get('key', 'geometry')}: {field} must be finite and positive")
    return value


def _projector(rows, geometry):
    liner_od = (_positive(geometry, "projector_stack_vacuum_inner_diameter_mm")
                + 2 * _positive(geometry, "vacuum_liner_wall_thickness_mm"))
    # The common return plates bridge the housing gaps. Treat the optical
    # parents as containers and delegate to the existing material check.
    validate_projector_iron(rows.values(), geometry)
    for key in ("dl_il_return_yoke", "il_p1_return_yoke", "p1_p2_return_yoke", "p2_exit_return_yoke"):
        if key not in rows:
            yield _result(_STACK[0], "missing_return_" + key, "review", f"Check continuity at {key}.")
        elif rows[key].get("material_class") != "soft_magnetic":
            yield _result(key, "projector_material", "review", "Verify the magnetic return material.")
    previous = None
    for key in _STACK:
        housing = rows[key + "_housing"]
        yoke = rows[key + "_yoke"]
        coil = rows[key + "_excitation_coil"]
        if previous:
            space = housing["local_start_z_mm"] - previous["local_end_z_mm"]
            expected = geometry["projector_stack_inter_lens_gap_mm"]
            match = isclose(space, expected, abs_tol=_TOL, rel_tol=0)
            yield _result(housing["key"], "projector_spacing", "pass" if match else "error",
                          f"Axial gap from {previous['key']}. Stack parameter {expected:g} mm.", space)
        previous = housing
        yield _clearance(yoke["key"], "projector_housing_clearance",
                         (housing["mechanical_inner_diameter_mm"] - yoke["mechanical_outer_diameter_mm"]) / 2,
                         "Radial space between the outer yoke and the structural housing.")
        yield _clearance(coil["key"], "projector_winding_clearance",
                         (yoke["mechanical_inner_diameter_mm"] - coil["mechanical_outer_diameter_mm"]) / 2,
                         "Radial space outside the winding pack and inside the return yoke.")
        turns = coil["winding_interval_turn_counts"]
        count = coil["winding_turn_count"]
        length = coil["local_end_z_mm"] - coil["local_start_z_mm"]
        width = (coil["mechanical_outer_diameter_mm"] - coil["mechanical_inner_diameter_mm"]) / 2
        if (not turns or any(type(n) is not int or n <= 0 for n in turns) or sum(turns) != count
                or length <= 0 or width <= 0):
            yield _result(coil["key"], "winding_pack", "error", "Check the pack section and interval turn counts.")
        else:
            yield _result(coil["key"], "winding_pack", "pass",
                          f"{length:g} mm by {width:g} mm, {count} turns, {length*width/count:g} mm² per turn "
                          "including insulation and voids. Conductor area remains independent.")
        poles = [rows[key + suffix] for suffix in ("_upper_pole", "_lower_pole")]
        for part, expected_class in ((coil, "insulated_copper_winding"), (housing, "non_magnetic_structural"),
                                     (yoke, "soft_magnetic"), *((pole, "soft_magnetic") for pole in poles)):
            if part.get("material_class") != expected_class:
                yield _result(part["key"], "projector_material", "review",
                              f"Review material assignment against the nominal {expected_class} role.")
        profiles = [radial_profile_mm(p, p["local_end_z_mm"] - p["local_start_z_mm"]) for p in poles]
        if all(profile is not None for profile in profiles):
            clearance = min(p[:, 1].min() for p in profiles) - liner_od / 2
            yield _clearance(key, "projector_liner_clearance", clearance,
                             f"Minimum radial gap between the pole pair and nominal Ø{liner_od:g} mm liner.")
        else:
            yield _result(key, "projector_liner_clearance", "review", "Inspect the custom pole contours.")
        gap = poles[1]["local_start_z_mm"] - poles[0]["local_end_z_mm"]
        reference = rows[key].get("pole_gap_role") == "optical_reference"
        detail = ("Section ends only. The optical reference need not equal this opening." if reference
                  else "Opposing pole faces at the mechanical gap datum.")
        yield _result(key, "projector_face_spacing", "pass" if gap > 0 else "error", detail, gap)


def _detectors(rows, geometry):
    chamber, aperture = rows[_CHAMBER], rows[_DPA]
    thickness = _positive(aperture, "plate_thickness_mm")
    mid = aperture["local_center_z_mm"]
    seated = (abs(mid - chamber["local_start_z_mm"]) <= _TOL
              and abs(mid - rows["projector_lens_2_housing"]["local_end_z_mm"]) <= _TOL)
    yield _result(_DPA, "dpa_datum", "pass" if seated else "error",
                  f"Plate centred at the P2 / chamber joint. Physical thickness {thickness:g} mm.", mid)
    bore = _positive(aperture, "mechanical_bore_diameter_mm")
    outer = _positive(aperture, "mechanical_outer_diameter_mm")
    yield _result(_DPA, "dpa_plate_land", "pass" if bore < outer else "error",
                  "Radial plate width outside the opening. The fixed plate has no insertion travel.", (outer-bore)/2)
    yield _clearance(_DPA, "dpa_liner_clearance", (geometry["projector_stack_vacuum_inner_diameter_mm"]-outer)/2,
                     "Nominal outer rim clearance at the upstream liner. Plate material and mounting require evidence.")
    previous_end = mid + thickness/2
    keys = chamber["contained_recording_plane_keys"]
    for key in sorted(keys, key=lambda k: rows[k]["local_start_z_mm"]):
        part = rows[key]
        yield _clearance(key, "receiver_axial_clearance", part["local_start_z_mm"]-previous_end,
                         "Axial space from the preceding plate or inserted receiver slab.")
        previous_end = part["local_end_z_mm"]
        yield from _receiver(part, chamber)
    camera = rows["camera"]
    housing = rows.get("camera_recording_housing")
    if housing:
        yield from _receiver(camera, housing)
    else:
        validate_detector_footprint(camera)
        yield _result("camera", "camera_enclosure", "review",
                      "No separate camera housing is declared. Verify support and vacuum coverage beyond the chamber.",
                      camera["local_end_z_mm"]-chamber["local_end_z_mm"])


def _receiver(part, housing):
    key = part["key"]
    footprint = validate_detector_footprint(part)
    radius = part["outer_width_mm"] / 2 * (sqrt(2) if footprint == "square" else 1.)
    radial = _positive(housing, "mechanical_inner_diameter_mm") / 2 - radius
    yield _clearance(key, "receiver_radial_clearance", radial,
                     f"Centred {footprint} footprint inside {housing['key']}. Excludes mounts and insertion sweep.")
    axial = min(part["local_start_z_mm"]-housing["local_start_z_mm"],
                housing["local_end_z_mm"]-part["local_end_z_mm"])
    yield _result(key, "receiver_containment", "pass" if axial >= -_TOL else "error",
                  "Minimum axial margin to the housing ends. A flush end face is allowed.", axial)
    if key == "flu_screen":
        rotation = part.get("model_3d", {}).get("transform", {}).get("rotation_deg", (0., 0., 0.))
        tilted = any(abs(v) > _TOL for v in (*rotation[:2], part.get("rotation_x_mrad", 0.),
                                             part.get("rotation_y_mrad", 0.)))
        valid = not tilted and part.get("signal_collection_surface") == "upstream_top_surface"
        yield _result(key, "inserted_screen_normal", "pass" if valid else "review",
                      "The inserted collection surface should face upstream normal to the beam.")


def _filter(rows):
    aperture = rows["energy_filter_entrance_aperture"]
    yield _clearance(aperture["key"], "filter_entrance_clearance",
                     aperture["local_start_z_mm"] - rows["camera"]["local_end_z_mm"],
                     "Axial space from the camera end to the filter entrance assembly.")
    prism = rows[_PRISM]
    radius = _positive(prism, "prism_radius_mm")
    channel = _positive(prism, "radial_clear_half_width_mm")
    yield _result(_PRISM, "sector_inner_radius", "pass" if radius > channel else "error",
                  "Inside radius of the curved channel. The cited bend is a topology example only.",
                  radius-channel, source=_BEND)
    # S coordinates have separate origins. The prism channel is the boundary
    # between the two straight runs. Fringe fields are not physical housings.
    runs = {"branch_entrance": [], "prism_exit": []}
    carriers = 0
    for key, part in rows.items():
        if not part.get("branch_path_only") or key == _PRISM:
            continue
        profile = part["mechanical_profile"]
        if profile == "eftem_output_reference_plane":
            continue  # Optional logical output, with no allocated housing.
        if profile == "energy_filter_multipole_carrier":
            carriers += 1
            wall = _positive(part, "mechanical_outer_radius_mm") - _positive(part, "mechanical_bore_radius_mm")
            yield _result(key, "filter_carrier_wall", "pass" if wall > 0 else "error",
                          "Available radial depth around the bore for poles, windings and return.", wall)
        if profile == "xo_energy_slit_assembly":
            # The drawing gives clearance in two directions, not a circular bore.
            _positive(part, "clear_height_mm")
            _positive(part, "maximum_gap_mm")
            if part["path_reference"] != "prism_exit":
                yield _result(key, "filter_slit_datum", "review",
                              "Verify the slit plane downstream of the dispersive element.", source=_SLIT)
        ref = part["path_reference"]
        centre = part["path_center_mm"]
        if profile == "zebra_eels_detector":
            # Detector reads at the front face. Its backing runs downstream.
            start, stop = centre, centre + _positive(part, "mechanical_housing_depth_mm")
        else:
            length_field = {"xo_energy_slit_assembly": "blade_thickness_mm",
                            "fast_electrostatic_shutter": "electrode_length_mm",
                            "electrostatic_camera_deflector": "electrode_length_mm"}.get(profile, "housing_length_mm")
            if profile == "xo_energy_slit_assembly" and "blade_mount_depth_mm" in part:
                length_field = "blade_mount_depth_mm"
            half = _positive(part, length_field) / 2
            start, stop = centre - half, centre + half
            if "clear_bore_diameter_mm" in part or "electrode_gap_mm" in part:
                field = "clear_bore_diameter_mm" if "clear_bore_diameter_mm" in part else "electrode_gap_mm"
                if _positive(part, field) >= _positive(part, "mechanical_outer_diameter_mm"):
                    yield _result(key, "filter_electrode_envelope", "error",
                                  f"{field} leaves no space for the enclosing hardware.")
        runs[ref].append((start, stop, key))

    target = rows["energy_filter"]["confirmed_multipole_count"]
    yield _result("energy_filter", "filter_carrier_count", "pass" if carriers == target else "error",
                  f"{carriers} carrier envelopes. The configured branch specifies {target}.")
    for ref, spans in runs.items():
        entrance = ref == "branch_entrance"
        end = aperture["local_end_z_mm"] - rows["energy_filter"]["local_center_z_mm"] if entrance else 0.
        previous = aperture["key"] if entrance else _PRISM
        if spans and "prism_winding_overhang_mm" in prism:
            overhang = _positive(prism, "prism_winding_overhang_mm")
            room = (prism["path_entrance_mm"] - max(stop for _, stop, _ in spans)
                    if entrance else min(start for start, _, _ in spans))
            side = "entrance" if entrance else "exit"
            yield _clearance(_PRISM, f"prism_{side}_winding_clearance", room - overhang,
                             f"Space between the {side} end turn and the nearest carrier.")
        for start, stop, key in sorted(spans):
            yield _clearance(key, "filter_path_spacing", start-end,
                             f"Envelope spacing from {previous} on {ref} at s = {start:g} mm.",
                             source=_SLIT if key == "energy_filter_slit" else None)
            if stop > end:
                previous, end = key, stop
        if entrance:
            yield _clearance(_PRISM, "filter_path_spacing", prism["path_entrance_mm"]-end,
                             f"Path clearance from {previous} to the prism entrance.")


def _zebra(rows):
    from temsim.cad.detectors import EELS_SOURCE, INDIRECT_SOURCE, validate_detector_material_geometry

    key = "energy_filter_zebra"
    part = rows[key]
    validate_detector_material_geometry(part, rows)
    if (part["strip_count"], part["pixels_per_strip"], part["alignment_pixels_non_dispersive"],
            part["alignment_pixels_dispersive"], part["strip_pixel_pitch_um"]) != (5, 2048, 256, 2048, 14):
        yield _result(key, "zebra_readout_reference", "review",
                      "The selected readout differs from the DS0510 reference. Check the detector variant.",
                      source=EELS_SOURCE)
    pitch = _positive(part, "strip_pixel_pitch_um") / 1000
    for field, pixels in (("strip_active_width_mm", "pixels_per_strip"),
                          ("alignment_active_width_mm", "alignment_pixels_dispersive"),
                          ("alignment_active_height_mm", "alignment_pixels_non_dispersive")):
        size = _positive(part, pixels) * pitch
        valid = abs(_positive(part, field)-size) < _TOL
        yield _result(key, "zebra_" + field, "pass" if valid else "error",
                      f"{field} should equal {part[pixels]} pixels at {pitch*1000:g} µm pitch.", size,
                      source=EELS_SOURCE)
    reserve = (part["mechanical_housing_depth_mm"] - part["mechanical_housing_wall_mm"]
               - part["mechanical_scintillator_thickness_mm"] - part["mechanical_optical_coupling_depth_mm"])
    yield _result(key, "zebra_rear_clearance", "pass" if reserve > 0 else "error",
                  "Backing clearance to rear wall. The reference illustrates indirect coupling only.",
                  reserve, source=INDIRECT_SOURCE)
    if "mechanical_sensor_thickness_mm" in part:
        free = reserve - part["mechanical_sensor_thickness_mm"] - part["mechanical_support_thickness_mm"]
        yield _result(key, "zebra_sensor_clearance", "pass" if free > 0 else "error",
                      "Free space behind the proposed photosensor and substrate.", free)


def check_recording(variant: str, rows: dict[str, dict], geometry: dict) -> list[dict]:
    """Check one resolved recording manifest without reading any excitation state."""
    if variant not in {"EnergyFilter", "NoEnergyFilter"}:
        return []
    groups = [(_STACK[0], _projector, (rows, geometry)), (_CHAMBER, _detectors, (rows, geometry))]
    if variant == "EnergyFilter":
        groups.extend([("energy_filter", _filter, (rows,)), ("energy_filter_zebra", _zebra, (rows,))])
    results = []
    for key, check, args in groups:
        try:
            results.extend(check(*args))
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            results.append(_result(key, check.__name__.strip("_") + "_geometry", "error",
                                   f"Cannot verify the complete group. Check {exc}."))
    return results
