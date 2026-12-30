"""Engineering solids for the post-column EELS branch, in millimetres.

The prism and carrier sections are the actual transverse FEM input. The
overhangs, insulating supports and moving blade hardware close the mechanical
model. The joint 3D magnetic solver in fem.eels_volume uses the winding
overhangs and clearances to close its impressed current paths.
"""

from dataclasses import replace
import math

import numpy as np

from temsim.cad.geometry import SolidSpec, annulus, box, difference, extrusion, revolve, sector, transformed
from temsim.fem.eels_magnets import part_sections


SHARED_SECTION = "eels-transverse-v1"
SOURCE = ("configs/physics/eels_magnets.toml", "configs/subassemblies/energy_filter.toml")
PRISM = "energy_filter_tapered_prism"


def _rotate(phi):
    c, s = math.cos(phi), math.sin(phi)
    return [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]


def _solid(part, region, material, shape, note):
    return SolidSpec(part["key"], region, material, shape, SOURCE, "engineering_reconstruction_not_oem", note)


def _mounted(items, origin, rotation):
    return tuple(
        replace(item, shape=transformed(item.shape, rotation=rotation.tolist(), offset=origin.tolist()))
        for item in items
    )


def prism_solids(part, by_key):
    from temsim.energy_filter_model_3d import _sector, _positive

    _, radius, angle, origin, _, _ = _sector(by_key)
    sections = part_sections("prism", part)
    depth = _positive(part, "prism_winding_overhang_mm")
    isolation = _positive(part, "prism_end_insulation_mm")
    if isolation >= depth:
        raise ValueError("Prism end insulation must leave room for the winding")
    # The winding ends project along the entrance/exit tangents, never
    # around a fictitious extra bend. Check both neighbouring straight runs.
    for row in by_key.values():
        if row.get("mechanical_profile") == "energy_filter_multipole_carrier":
            d = row["path_center_mm"]
            free = part["path_entrance_mm"] - d if row["path_reference"] == "branch_entrance" else d
            if free < depth + row["housing_length_mm"] / 2:
                raise ValueError("Prism winding end overlaps the adjacent M12 station")

    centre = origin + np.array([0.0, 0.0, -radius])
    # Local sweep +X starts along branch +Z. Sweep +Y is the entrance
    # tangent and local +Z is the magnetic gap direction.
    rotation = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]
    items = []
    for piece in sections:
        section = revolve([(float(y), float(radius + x)) for x, y in piece.xy_mm])
        section["span_deg"] = math.degrees(angle)
        shape = transformed(section, rotation=rotation, offset=centre.tolist())
        material = "soft_magnetic" if piece.material == "iron" else "copper_winding"
        items.append(
            _solid(
                part,
                piece.key,
                material,
                shape,
                "Tapered prism, shared FEM iron and winding sections swept along the bend.",
            )
        )

    by_name = {s.key: s.xy_mm for s in sections}
    for side in ("upper", "lower"):
        # Connect the two opposite through-page current domains around
        # the pole neck. The inset leaves a real gap behind the pack.
        x, y = by_name[f"coil_{side}_right"].T
        mid, height = float(y.mean()), float(np.ptp(y))
        for end, phi, sign in (("in", 0.0, 1.0), ("out", angle, -1.0)):
            radial = np.array([math.sin(phi), 0.0, math.cos(phi)])
            longitudinal = np.array([-math.cos(phi), 0.0, math.sin(phi)])
            frame = np.column_stack((radial, [0.0, 1.0, 0.0], longitudinal))
            bridge = difference(
                box((0.0, mid, sign * depth / 2), (2 * x.max(), height, depth)),
                box((0.0, mid, 0.0), (2 * x.min(), height + 1.0, 2 * isolation)),
            )
            shape = transformed(bridge, rotation=frame.tolist(), offset=(centre + radius * radial).tolist())
            items.append(
                _solid(
                    part,
                    f"coil_{side}_{end}",
                    "copper_winding",
                    shape,
                    "Bulk end turn with clearance to the iron face. End leads are omitted.",
                )
            )
    return tuple(items)


def m12_solids(part):
    """A full twelve-sector return and one closed bulk winding around each neck."""
    from temsim.energy_filter_model_3d import _positive

    pieces = {s.key: s.xy_mm for s in part_sections("quad", part)}
    half = _positive(part, "magnetic_support_length_mm") / 2
    length = _positive(part, "housing_length_mm") / 2
    angle = math.radians(part["pole_zero_angle_deg"])
    # All twelve saddles have one transverse geometry, including the
    # zero-current saddles of any individual multipole excitation.
    x, y = pieces["coil_01_plus"].T
    clearance = 0.2
    end = min(length, half + clearance + float(np.ptp(y)))
    if end <= half + clearance:
        raise ValueError("M12 housing has no space for insulated winding ends")
    cx, width = float(x.mean()), float(np.ptp(x))
    coil = difference(
        box((cx, 0.0, 0.0), (width, 2 * y.max(), 2 * end)),
        box((cx, 0.0, 0.0), (width + 1.0, 2 * y.min(), 2 * (half + clearance))),
    )
    items = []
    for k in range(12):
        name = f"pole_{k + 1:02d}"
        pole = extrusion(pieces[name].tolist(), -half, half)
        items.append(
            _solid(
                part,
                name,
                "soft_magnetic",
                transformed(pole, rotation=_rotate(angle)),
                "Shared FEM pole shoe, neck and return segment.",
            )
        )
        items.append(
            _solid(
                part,
                f"coil_{k + 1:02d}",
                "copper_winding",
                transformed(coil, rotation=_rotate(angle + k * math.pi / 6)),
                "Closed bulk winding. The end pack fits inside the carrier allocation.",
            )
        )
    outer = _positive(part, "mechanical_outer_radius_mm")
    iron = float(np.max(np.linalg.norm(pieces["pole_01"], axis=1)))
    # Match the polygonal return. Coarse display tessellation of a circular
    # annulus would otherwise cut through the adjacent iron segments.
    shell = difference(
        extrusion(_sleeve_section(outer), -length, length),
        extrusion(_sleeve_section(iron + 0.25 * (outer - iron)), -length - 1.0, length + 1.0),
    )
    items.append(
        _solid(
            part,
            "housing",
            "nonmagnetic_housing",
            shell,
            "Thin nonmagnetic carrier sleeve outside the complete iron return.",
        )
    )
    return items


def _sleeve_section(radius):
    theta = np.arange(72) * math.pi / 36.0
    return (radius * np.stack((np.cos(theta), np.sin(theta)), axis=1)).tolist()


def slit_solids(part, runtime):
    from temsim.energy_filter_model_3d import _positive, slit_opening_mm

    gap, center = slit_opening_mm(part, runtime)
    h, t, width, carriage, depth, rail = (
        _positive(part, f)
        for f in (
            "clear_height_mm",
            "blade_thickness_mm",
            "cad_blade_width_mm",
            "blade_carriage_width_mm",
            "blade_mount_depth_mm",
            "slit_guide_height_mm",
        )
    )
    if depth < t:
        raise ValueError("The EELS blade exceeds its axial support")
    items = []
    reach = part["maximum_gap_mm"] / 2 + width + carriage
    for sign, side in ((-1, "negative"), (1, "positive")):
        edge = center + sign * gap / 2
        blade = box((edge + sign * width / 2, 0.0, 0.0), (width, h, t))
        items.append(
            _solid(
                part,
                "blade_" + side,
                "electrode",
                blade,
                "Opposed slit blade positioned by the physical opening at XO.",
            )
        )
        mount = box((edge + sign * (width + carriage / 2), 0.0, 0.0), (carriage, h, depth))
        items.append(
            _solid(
                part,
                "carriage_" + side,
                "nonmagnetic_housing",
                mount,
                "Moving blade carriage outside the active slit.",
            )
        )
        guide = box((0.0, sign * (h + rail) / 2, 0.0), (2 * reach, rail, depth))
        items.append(
            _solid(
                part,
                "guide_" + side,
                "nonmagnetic_housing",
                guide,
                "Fixed transverse guide at the limit of the clear slit height.",
            )
        )
    return items


def electrode_solids(part):
    from temsim.energy_filter_model_3d import _positive

    profile = part["mechanical_profile"]
    radius = _positive(part, "mechanical_outer_diameter_mm") / 2
    wall = _positive(part, "support_sleeve_wall_mm")
    half = _positive(part, "electrode_length_mm" if "electrode_gap_mm" in part else "housing_length_mm") / 2
    if not wall < radius:
        raise ValueError("Insufficient electrode sleeve space")
    items = [
        _solid(
            part,
            "housing",
            "nonmagnetic_housing",
            annulus(-half, half, radius - wall, radius),
            "Nonmagnetic support sleeve inside the installed electrode envelope.",
        )
    ]
    if "electrode_gap_mm" in part:
        gap = _positive(part, "electrode_gap_mm")
        t = _positive(part, "electrode_thickness_mm")
        if gap / 2 + t >= radius - wall:
            raise ValueError("Deflection plates obstruct the electrode sleeve")
        width = 1.8 * math.sqrt((radius - wall) ** 2 - (gap / 2 + t) ** 2)
        for label, sign in (("negative", -1), ("positive", 1)):
            plate = box((0.0, sign * (gap + t) / 2, 0.0), (width, t, 2 * half))
            items.append(_solid(part, "electrode_" + label, "electrode", plate, "Finite parallel plate."))
            length = radius - wall - gap / 2 - t
            support = box((0.0, sign * (gap / 2 + t + length / 2), 0.0), (width / 4, length, half))
            # Clip each stand-off at the cylindrical socket.
            support = difference(support, annulus(-half, half, radius - wall, 2 * radius))
            items.append(
                _solid(
                    part,
                    "insulator_" + label,
                    "insulator",
                    support,
                    "Dielectric stand-off behind the deflection plate.",
                )
            )
        return items
    inner = _positive(part, "clear_bore_diameter_mm") / 2
    if profile == "electrostatic_quadrupole":
        span = _positive(part, "electrode_span_deg")
        if span >= 90 or part["electrode_count"] != 4:
            raise ValueError("Expected four separated quadrupole electrodes")
        end = inner + 0.72 * (radius - inner)
        if end >= radius - wall:
            raise ValueError("Quadrupole electrodes lack clearance")
        for k in range(4):
            items.append(
                _solid(
                    part,
                    f"electrode_{k + 1}",
                    "electrode",
                    sector(-half, half, inner, end, 90 * k, span),
                    "Quadrupole electrode. The dynamic-focus station is mechanical only.",
                )
            )
            items.append(
                _solid(
                    part,
                    f"insulator_{k + 1}",
                    "insulator",
                    sector(-half / 2, half / 2, end, radius - wall, 90 * k, span),
                    "Dielectric quadrant between the electrode and the sleeve.",
                )
            )
    else:
        end = inner + _positive(part, "electrode_wall_mm")
        if end >= radius - wall:
            raise ValueError("Bias electrode lacks insulation clearance")
        items.append(
            _solid(
                part,
                "electrode_tube",
                "electrode",
                annulus(-half, half, inner, end),
                "Open bias electrode at the configured bore.",
            )
        )
        for label, sign in (("in", -1), ("out", 1)):
            z = sign * 0.75 * half
            items.append(
                _solid(
                    part,
                    "insulator_" + label,
                    "insulator",
                    annulus(z - 0.15 * half, z + 0.15 * half, end, radius - wall),
                    "Dielectric centering ring for the isolated bias tube.",
                )
            )
    return items


def filter_detail(part, by_key, runtime):
    """Return only explicitly configured solid details. Older drafts retain their envelopes."""
    from temsim.energy_filter_model_3d import energy_filter_frame_mm

    profile = part.get("mechanical_profile")
    shared = by_key.get(PRISM, {}).get("spectrometer_magnet_geometry")
    if shared and profile in ("tapered_sector_prism", "energy_filter_multipole_carrier"):
        if shared != SHARED_SECTION:
            raise ValueError("Unsupported spectrometer magnet cross section")
        if profile == "tapered_sector_prism":
            return prism_solids(part, by_key)
        items = m12_solids(part)
    elif profile == "xo_energy_slit_assembly" and "blade_mount_depth_mm" in part:
        items = slit_solids(part, runtime)
    elif "support_sleeve_wall_mm" in part:
        items = electrode_solids(part)
    else:
        return None
    return _mounted(items, *energy_filter_frame_mm(part, by_key))
