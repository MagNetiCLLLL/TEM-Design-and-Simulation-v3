"""Finite, grounded camera drifts. TEM uses the same fixed exit kit at every zoom."""
from dataclasses import replace
import json

import numpy as np

from temsim.module_manifest import read_document
from temsim.physics.hard_edge_lens import installed_column_parts
from .profiles import input_file, load_profile


START = 3474.65
END = 3586.65
BORE = 14.
WALL = .75
STOP = (START, END, BORE, "camera_adapter")
DPA = "projection_chamber_dpa_aperture"
SHOULDER = 3080.
CENTRE = 3186.9
THROAT = 16.
OPENING = 14.
OUTLET = 41.
STOCK_DPA = (3186.8, 3187., 6., DPA)
WIDE_STOPS = ((SHOULDER, STOCK_DPA[1], THROAT, "grounded_liner"),
              (*STOCK_DPA[:2], OPENING, DPA),
              (STOCK_DPA[1], END, OUTLET, "camera_adapter"))
SCREEN = 3314.15


def _exit_stops(end):
    """Inserting the screen terminates the ray before the camera in the same tube."""
    return (*WIDE_STOPS[:2], (STOCK_DPA[1], end, OUTLET, "camera_adapter"))


def adapter_manifest(*, wide=False):
    if wide:
        return dict(schema="tem-b-wide-exit-v1", start_mm=SHOULDER, end_mm=END,
                    length_mm=END-SHOULDER, inlet_radius_mm=10., throat_radius_mm=THROAT,
                    dpa_z_mm=CENTRE, dpa_radius_mm=OPENING, dpa_plate_radius_mm=THROAT,
                    dpa_thickness_mm=.2, inner_radius_mm=OUTLET, outer_radius_mm=OUTLET+WALL,
                    wall_mm=WALL, sensor_width_mm=57.344,
                    scope="Proposed grounded nonmagnetic outlet, fixed DPA and holder in the flared P2 exit. "
                          "Upstream detectors retracted. Pumping, side pockets and mechanical fit unverified.")
    return dict(schema="normal-b-camera-adapter-v1", start_mm=START, end_mm=END,
                length_mm=END-START, inlet_radius_mm=10., inner_radius_mm=BORE,
                outer_radius_mm=BORE+WALL, wall_mm=WALL, sensor_width_mm=57.344,
                scope="Engineering proposal for a grounded stepped tube in the field-free camera drift. "
                      "BF retracted. DPA unchanged. Housing fit and mechanical sign-off pending.")


def validate_adapter(receipt):
    """Do not report the expanded field for a trace with a different liner."""
    geometry = receipt["geometry"]
    from .projection_state import family_of
    wide = family_of(receipt) == "wide"
    screen = wide and geometry["detector"] == "flu_screen"
    end = SCREEN if screen else END
    expected = _exit_stops(end) if wide else (STOP,)
    start = expected[0][0]
    tail = [s for s in geometry["stops"] if s["end_mm"] > start]
    if (receipt.get("camera_adapter") != adapter_manifest(wide=wide)
            or not (screen or geometry["detector"] == "camera") or geometry["detector_z_mm"] != end
            or tail != [dict(start_mm=a, end_mm=b, radius_mm=r, key=k) for a, b, r, k in expected]
            or wide and (geometry["planes_mm"].get(DPA) != CENTRE
                         or geometry["outer_mm"] != (40. if screen else 28.672)
                         or sum(s["key"] == DPA for s in geometry["stops"]) != 1
                         or not any(s["end_mm"] == start and s["radius_mm"] == 10.
                                    and s["key"] == "grounded_liner" for s in geometry["stops"]))):
        raise ValueError("Inconsistent Normal B camera adapter. Recalibrate.")


def camera_adapter(profile, geometry, *, wide=False):
    """Replace only the specified shells and retain both faces of the fixed DPA."""
    from .image_column import SHIFT
    column, recording = (read_document(input_file(profile, name))
                         for name in ("column_manifest", "recording_manifest"))
    parts = {p["key"]: p for p in installed_column_parts(column, recording)}
    bf, camera = parts["bf"], parts["camera"]
    z = geometry.planes_mm
    start = z["bf"] + bf["length_mm"]
    span = camera["local_start_z_mm"] - bf["local_end_z_mm"]
    screen = wide and geometry.detector == "flu_screen"
    if (not (screen or geometry.detector == "camera") or bf["mechanical_profile"] != "retractable_detector_plane"
            or not np.allclose([start, z["camera"], geometry.detector_z_mm, span, camera["outer_width_mm"]],
                               [START, END, SCREEN if screen else END, END-START, 57.344], atol=1.e-9, rtol=0.)):
        raise ValueError("Unexpected BF or camera assembly for the stepped adapter")
    shells = load_profile(input_file(profile, "electrodes"))["request"]["grounded_liner"]
    if wide:
        return _wide_exit(profile, geometry, parts, shells)
    span = [s for s in shells if abs(s["start_m"]*1000+SHIFT-START) < 1.e-9
            and abs(s["stop_m"]*1000+SHIFT-END) < 1.e-9]
    if len(span) != 1 or not np.allclose([span[0]["inner_m"]*1000, span[0]["outer_m"]*1000],
                                         [10., 10.+WALL], atol=1.e-9, rtol=0.):
        raise ValueError("The installed vacuum shell differs from the proposed adapter interface")
    tail = [s for s in geometry.stops if s[1] > START]
    if len(tail) != 1 or tail[0][0] >= START or tail[0][1:] != (END, 10., "grounded_liner"):
        raise ValueError("Invalid or occupied BF to camera drift")
    inlet = (tail[0][0], START, 10., "grounded_liner")
    upstream = [s for s in geometry.stops if s[1] <= START]
    return replace(geometry, stops=tuple(sorted([*upstream, inlet, STOP])))


def _wide_exit(profile, geometry, parts, shells):
    from .image_column import SHIFT
    from .projector_field import _extract
    origin, _, _, _, recipe = _extract(profile)
    offset = origin + SHIFT
    spec = json.loads(recipe)
    # Include intersections at the shoulder even for sloping pole faces.
    cut = SHOULDER-offset
    for section in spec["iron"].values():
        polygon = section["zr_mm"]
        for (z, r), (v, s) in zip(polygon, polygon[1:]+polygon[:1]):
            if ((z >= cut and (r <= THROAT+WALL or z+offset > STOCK_DPA[1]))
                    or min(z, v) < cut < max(z, v) and r+(s-r)*(cut-z)/(v-z) <= THROAT+WALL):
                raise ValueError("P2 iron obstructs the wider outlet")
    if any(pack["stop"] > cut and (pack["inner"] <= THROAT+WALL or pack["stop"]+offset > STOCK_DPA[1])
           for group in spec["packs"].values() for pack in group):
        raise ValueError("A winding obstructs the wider outlet")
    chamber = parts["post_projector_detector_chamber"]
    housing = parts["camera_recording_housing"]
    plate = parts[DPA]
    end = geometry.detector_z_mm
    if (geometry.planes_mm[DPA] != CENTRE or geometry.outer_mm != (40. if end == SCREEN else 28.672)
            or plate["mechanical_profile"] != "fixed_differential_pumping_aperture"
            or plate["plate_thickness_mm"] != .2 or plate["mechanical_outer_diameter_mm"] != 20.
            or not np.isclose(chamber["local_start_z_mm"]+offset, CENTRE, rtol=0., atol=1.e-9)
            or chamber["local_end_z_mm"] != housing["local_start_z_mm"]
            or housing["local_end_z_mm"]+offset < END
            or min(chamber["mechanical_inner_diameter_mm"], housing["mechanical_inner_diameter_mm"])
            <= 2*(OUTLET+WALL)
            or any(parts[key]["mechanical_profile"] != "retractable_detector_plane"
                   for key in ("haadf", "flu_screen", "df", "bf"))
            or any(not np.allclose([row["inner_m"], row["outer_m"]], [.01, .01075], atol=1.e-12, rtol=0.)
                   for row in shells
                   if row["stop_m"]*1000+SHIFT > SHOULDER and row["start_m"]*1000+SHIFT < END)):
        raise ValueError("Incompatible fixed DPA or camera chamber")
    tail = [s for s in geometry.stops if s[1] > SHOULDER]
    if (len(tail) != 2 or tail[0][0] >= SHOULDER or tail[0][1:] != (end, 10., "grounded_liner")
            or tail[1] != STOCK_DPA):
        raise ValueError("Expected a stock liner and fixed DPA downstream of the shoulder")
    inlet = (tail[0][0], SHOULDER, 10., "grounded_liner")
    upstream = [s for s in geometry.stops if s[1] <= SHOULDER]
    return replace(geometry, stops=tuple(sorted([*upstream, inlet, *_exit_stops(end)])))


def check_adapter_drift(geometry, field, spline, nodes, hexes, cs_index):
    """Prove zero field through the whole wider bore, including axial interpolation."""
    z = field.z_mm
    screen = geometry.detector == "flu_screen"
    end = SCREEN if screen else END
    wide = _exit_stops(end)[-1] in geometry.stops
    start = SHOULDER if wide else START
    expected = _exit_stops(end) if wide else (STOP,)
    i = np.searchsorted(z, start, side="right") - 1
    basis = field.bz_t_r if hasattr(field, "bz_t") else field.bz_t_per_a_r
    if (not (geometry.detector == "camera" or screen and wide) or geometry.detector_z_mm != end
            or tuple(s for s in geometry.stops if s[1] > start) != expected or cs_index >= 0
            or any(s[2] > field.radii_mm[-1]+1.e-9 for s in geometry.stops if s[0] < start)
            or i < 4 or np.any(basis[i-4:]) or np.any(spline.c[:, i:])
            or (hexes is not None and np.any(hexes[nodes >= start]))):
        raise ValueError("Camera adapter requires a field-free drift including the spline guard")
