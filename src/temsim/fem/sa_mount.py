"""A common fixed axial station for Normal B imaging and diffraction."""
from dataclasses import replace

import numpy as np

from temsim.module_manifest import read_document
from temsim.physics.hard_edge_lens import installed_column_parts
from .profiles import input_file, load_profile, validate_gun_handoff


KEY = "selected_area_aperture"
Z_MM = 1715.120346  # Mechanical set point shared by all calibrated B magnifications.
HALF_MM = .1
PREVIOUS_MM = 2424.4
SLIDE_LENGTH_MM = 6.
SLIDE_OD_MM = 36.


def mount_manifest():
    return dict(schema="normal-b-internal-sa-v1", centre_mm=Z_MM, foil_mm=2*HALF_MM,
                length_mm=SLIDE_LENGTH_MM, outer_diameter_mm=SLIDE_OD_MM, clear_bore_mm=5.76,
                previous_mm=PREVIOUS_MM,
                scope="Proposed grounded nonmagnetic slide inside the lower OL sleeve. "
                      "The previous station is an empty spacer. Feedthrough and CAD fit are unverified.")


def install(profile, geometry):
    """Move the foil and both plate faces, keeping the liner and all other datums fixed."""
    column, recording = (read_document(input_file(profile, key))
                         for key in ("column_manifest", "recording_manifest"))
    parts = {p["key"]: p for p in installed_column_parts(column, recording)}
    origin = validate_gun_handoff(profile) - column["ports"]["entrance"]["local_z_mm"]
    sleeve = parts["objective_lower_electronics_sleeve"]
    left = origin + max(parts["descan_deflector"]["local_end_z_mm"],
                        parts["image_diffraction_deflector"]["local_end_z_mm"], sleeve["local_start_z_mm"])
    right = origin + min(parts["objective_stigmator"]["local_start_z_mm"], sleeve["local_end_z_mm"])
    z = Z_MM
    start, end = z - SLIDE_LENGTH_MM/2, z + SLIDE_LENGTH_MM/2
    if not (left < start < end < right and SLIDE_OD_MM < sleeve["mechanical_inner_diameter_mm"]
            and geometry.planes_mm.get(KEY) == PREVIOUS_MM and parts[KEY]["plate_thickness_mm"] == 2*HALF_MM):
        raise ValueError("Incompatible Normal B selected-area aperture mounting gap")
    liner = load_profile(input_file(profile, "electrodes"))["request"]["grounded_liner"]
    shells = [s for s in liner if s["start_m"]*1000 <= start and s["stop_m"]*1000 >= end]
    if (len(shells) != 1 or not np.allclose([shells[0]["inner_m"], shells[0]["outer_m"]],
                                             [.00288, .00313], rtol=0., atol=1.e-12)):
        raise ValueError("Unexpected liner at the selected-area aperture")
    stops = []
    for a, b, radius, name in geometry.stops:
        if name == KEY:
            if not np.allclose([a, b], [PREVIOUS_MM-HALF_MM, PREVIOUS_MM+HALF_MM], rtol=0., atol=1.e-9):
                raise ValueError("Unexpected original selected-area foil")
            a, b = z-HALF_MM, z+HALF_MM
        elif a < end and b > start and (name != "grounded_liner" or abs(radius-2.88) > 1.e-9):
            raise ValueError("Obstruction in the selected-area slide envelope")
        stops.append((a, b, radius, name))
    planes = tuple((k, z if k == KEY else pos) for k, pos in geometry._planes)
    return replace(geometry, _planes=planes, stops=tuple(sorted(stops)))


def validate_mount(receipt):
    """Check the physical plane and both foil faces when reopening a projection."""
    geometry = receipt["geometry"]
    manifest = mount_manifest()
    z = manifest["centre_mm"]
    stops = [s for s in geometry["stops"] if s["key"] == KEY]
    if (any(receipt.get("sa_mount", {}).get(k) != v for k, v in manifest.items())
            or geometry["planes_mm"].get(KEY) != z
            or len(stops) > 1 or any(s["start_mm"] != z-HALF_MM or s["end_mm"] != z+HALF_MM
                                     or not 0. < s["radius_mm"] <= 1. for s in stops)):
        raise ValueError("Inconsistent Normal B selected-area aperture station. Recalibrate.")
