"""Independent check of the first specimen image at the physical SA station."""
from __future__ import annotations

from copy import copy

import numpy as np
from scipy.interpolate import CubicSpline


TOLERANCE_MM = .001


def _station(cal, planes):
    images = cal["intermediate_planes"]["images"]
    z = planes["selected_area_aperture"]
    imaging = cal.get("mode") != "diffraction"
    if (not images or (imaging and len(images) != 4) or not np.isfinite(z)
            or not np.all(np.diff([cal["sample_z_mm"], *(p["z_mm"] for p in images),
                                    cal["detector_z_mm"]]) > 0.)
            or any(not np.isfinite(p["a"]) or p["a"] == 0. for p in images)):
        raise ValueError("Expected ordered images with nonzero gain and four for SA imaging")
    first = images[0]
    error = first["z_mm"] - z
    if abs(error) > TOLERANCE_MM:
        raise ValueError(f"First image misses the SA aperture plane by {error:+.7g} mm")
    return dict(aperture_z_mm=z, image_z_mm=first["z_mm"], error_mm=error,
                magnification=abs(first["a"]), tolerance_mm=TOLERANCE_MM)


def sa_check(tracer, cal):
    """Check angular independence with particle transport on the unmodified FEM mesh.

    Observe the six neighbouring integration nodes on a shallow copy. The camera
    display grid is coarser and the aperture can be retracted. Neither inserting
    the foil nor forcing an extra integration step at its centre is necessary.
    """
    station = _station(cal, tracer.geometry.planes_mm)
    z = station["aperture_z_mm"]
    probe = copy(tracer)
    j = int(np.searchsorted(probe.z, z))
    if j < 4 or j + 3 >= len(probe.z):
        raise ValueError("Missing integration nodes around the SA aperture")
    probe.obs = np.r_[0, j-3:j+3, len(probe.z)-1]
    step = 1.e-8
    states = np.empty((8, 4))
    states[::2] = step*np.eye(4)
    states[1::2] = -states[::2]
    rays = probe.trace(states, cal["energy_ev"], canonical=True, keep=len(states))
    positions = rays.xy_mm[:, 1:-1]
    if not np.isfinite(positions).all():
        raise ValueError("Obstructed reference rays at the SA aperture")
    xy = CubicSpline(rays.z_mm[1:-1], positions, axis=1)(z)
    # Each row is the signed response to one input coordinate in the lab frame.
    blocks = (xy[::2]-xy[1::2])/(2.*step)
    a, b = blocks[:2], blocks[2:]
    gain = np.linalg.svd(a, compute_uv=False)
    b_norm = float(np.linalg.norm(b, ord=2))
    # At a round-lens image B = 0 and A D = 1. In the lab both blocks
    # rotate together, so -A·B estimates image z minus the station z.
    error = float(-.5*np.sum(a*b))
    if (np.max(abs(gain/station["magnification"]-1.)) > .001
            or b_norm*gain[0] > TOLERANCE_MM):
        raise ValueError(f"SA particle pencil failed at {z:g} mm, estimated axial error {error:+.7g} mm")
    return dict(station, status="PASS", pencil_error_mm=error, pencil_magnification=float(gain[0]),
                pencil_b_norm_mm=b_norm, canonical_step=step)


def validate_sa(cal, planes):
    """Reject an archived SA overlay with no conjugacy check or a different station."""
    record = cal.get("sa_plane", {})
    if (record.get("status") != "PASS"
            or not all(np.isfinite(record.get(k, np.nan)) for k in
                       ("pencil_error_mm", "pencil_magnification", "pencil_b_norm_mm"))
            or any(record.get(k) != v for k, v in _station(cal, planes).items())
            or not abs(record["pencil_error_mm"]) <= TOLERANCE_MM
            or not abs(record["pencil_magnification"]/record["magnification"]-1.) <= .001
            or not 0. <= record["pencil_b_norm_mm"]*record["pencil_magnification"] <= TOLERANCE_MM):
        raise ValueError("Missing or inconsistent first-image SA aperture check. Recalibrate.")
