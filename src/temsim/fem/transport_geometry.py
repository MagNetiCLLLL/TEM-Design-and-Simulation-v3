"""Tracking geometry shared by newly emitted FEM populations and single electrons."""

import numpy as np

from temsim.optics.electron_gun import FieldEmissionGun


def gun_transport_geometry(request):
    """Combine the solved electrodes with the installed unpowered stops in hit order."""
    gun = FieldEmissionGun()
    start = request["domain"]["gun_exit_m"]
    stops = [row for row in request["rings"] if row["start_m"] <= start]
    stops += request["floating_conductors"] + request["dielectrics"]
    for key, body in (("gun_deflector_bore", gun.deflector), ("gun_stigmator_bore", gun.stigmator)):
        centre = body.mechanical_center_from_tip_mm
        half = body.mechanical_length_mm / 2
        stops.append(dict(key=key, start_m=(centre-half)*.001, stop_m=(centre+half)*.001,
                          inner_m=body.mechanical_clear_bore_diameter_mm*.0005,
                          outer_m=body.mechanical_outer_diameter_mm*.0005, potential_rise_v=0.0))
    wall = request["grounded_liner"][0]
    stops.append(dict(key="outside_outlet_entrance", start_m=wall["start_m"], stop_m=wall["start_m"],
                      inner_m=wall["outer_m"], outer_m=gun.accelerator.mechanical_outer_diameter_mm*.0005))
    return dict(gun_stops=stops, minimum_ring_bore_m=min(s["inner_m"] for s in stops), gun_exit_m=start)


def column_reference_grid(request, specimen_upper_surface_z_mm):
    """Resolve both foil faces before column_grid inserts magnetic knots and landmarks."""
    start = request["domain"]["gun_exit_m"]
    stop = specimen_upper_surface_z_mm * .001
    if not (np.isfinite(start) and np.isfinite(stop) and 0 < start < stop):
        raise ValueError("The specimen must be downstream of the FEM gun exit.")
    boundaries = [start, stop]
    for row in request["rings"] + request["grounded_liner"]:
        boundaries.extend(x for x in (row["start_m"], row["stop_m"]) if start < x < stop)
    faces = np.unique(boundaries)
    return np.concatenate([np.linspace(a, b, max(1, int(np.ceil((b-a)/.00025))), endpoint=False)
                           for a, b in zip(faces[:-1], faces[1:])] + [faces[-1:]])
