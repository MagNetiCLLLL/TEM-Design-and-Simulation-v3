"""Proposed stepped vacuum tube between the retracted BF station and camera."""
from dataclasses import replace

import numpy as np

from temsim.module_manifest import read_document
from temsim.physics.hard_edge_lens import installed_column_parts
from .profiles import input_file, load_profile


START = 3474.65
END = 3586.65
BORE = 14.
WALL = .75
STOP = (START, END, BORE, "camera_adapter")


def adapter_manifest():
    return dict(schema="normal-b-camera-adapter-v1", start_mm=START, end_mm=END,
                length_mm=END-START, inlet_radius_mm=10., inner_radius_mm=BORE,
                outer_radius_mm=BORE+WALL, wall_mm=WALL, sensor_width_mm=57.344,
                scope="Engineering proposal for a grounded stepped tube in the field-free camera drift. "
                      "BF retracted. DPA unchanged. Housing fit and mechanical sign-off pending.")


def validate_adapter(receipt):
    """Do not report the expanded field for a trace with a different liner."""
    geometry = receipt["geometry"]
    tail = [s for s in geometry["stops"] if s["end_mm"] > START]
    if (receipt.get("camera_adapter") != adapter_manifest()
            or geometry["detector"] != "camera" or geometry["detector_z_mm"] != END
            or tail != [dict(start_mm=START, end_mm=END, radius_mm=BORE, key=STOP[3])]):
        raise ValueError("Inconsistent Normal B camera adapter. Recalibrate.")


def camera_adapter(profile, geometry):
    """Retain every existing stop up to the downstream face of the BF detector."""
    from .image_column import SHIFT
    column, recording = (read_document(input_file(profile, name))
                         for name in ("column_manifest", "recording_manifest"))
    parts = {p["key"]: p for p in installed_column_parts(column, recording)}
    bf, camera = parts["bf"], parts["camera"]
    z = geometry.planes_mm
    start = z["bf"] + bf["length_mm"]
    span = camera["local_start_z_mm"] - bf["local_end_z_mm"]
    if (geometry.detector != "camera" or bf["mechanical_profile"] != "retractable_detector_plane"
            or not np.allclose([start, z["camera"], geometry.detector_z_mm, span, camera["outer_width_mm"]],
                               [START, END, END, END-START, 57.344], atol=1.e-9, rtol=0.)):
        raise ValueError("Unexpected BF or camera assembly for the stepped adapter")
    shells = load_profile(input_file(profile, "electrodes"))["request"]["grounded_liner"]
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


def check_adapter_drift(geometry, field, spline, nodes, hexes, cs_index):
    """Prove zero field through the whole wider bore, including axial interpolation."""
    z = field.z_mm
    i = np.searchsorted(z, START, side="right") - 1
    basis = field.bz_t_r if hasattr(field, "bz_t") else field.bz_t_per_a_r
    if (geometry.detector != "camera" or geometry.detector_z_mm != END
            or STOP not in geometry.stops or cs_index >= 0
            or any(s[2] > field.radii_mm[-1]+1.e-9 for s in geometry.stops if s != STOP)
            or i < 4 or np.any(basis[i-4:]) or np.any(spline.c[:, i:])
            or (hexes is not None and np.any(hexes[nodes >= START]))):
        raise ValueError("Camera adapter requires a field-free drift including the spline guard")
