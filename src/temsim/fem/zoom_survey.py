"""Finite-field checks for a solved FEM imaging projector in camera coordinates."""
from __future__ import annotations

import numpy as np

from .projector_turns import TURNED


def _axis(validation, target_angle):
    # verify_projector emits one output vector per input direction, in rows.
    matrix = np.asarray(validation["xy_blocks"], dtype=float)[:2].T
    if (matrix.shape != (2, 2) or not np.isfinite(matrix).all()
            or np.linalg.det(matrix) <= 0.):
        raise ValueError("The camera pencil has a singular or reflected position map")
    (a, b), (c, d) = matrix
    angle = float(np.degrees(np.arctan2(c-b, a+d)))
    gains = np.linalg.svd(matrix, compute_uv=False)
    return dict(magnification=float(gains[0]), min_magnification=float(gains[1]),
                rotation_deg=angle, angle_error_deg=(angle-target_angle+180.) % 360.-180.)


def _census(geometry, indices, z, hit):
    """Distinguish detector misses, axial reversals, apertures and individual bores."""
    blocked = indices >= 0
    turned = indices == TURNED
    missed = (indices == -1) & ~hit
    if np.any(hit & (indices != -1)) or not np.all(hit | blocked | turned | missed):
        raise ValueError("Unclassified survey trajectory")
    stops, details = {}, []
    for i in np.unique(indices[blocked]):
        _, _, radius, name = geometry.stops[i]
        lost_z = z[indices == i]
        stops[name] = stops.get(name, 0) + len(lost_z)
        details.append(dict(index=int(i), key=name, radius_mm=radius, rays=len(lost_z),
                            z_min_mm=float(lost_z.min()), z_max_mm=float(lost_z.max())))
    return dict(rays=len(hit), hits=int(hit.sum()), blocked=int(blocked.sum()),
                missed=int(missed.sum()), turned=int(turned.sum()), stops=stops, stop_details=details)


def _bounds(rings, condition):
    # Stop at the first failed ring even when the outer mapping folds back onto the chip.
    lower = 0.
    for radius in sorted(rings):
        if not rings[radius][condition]:
            return lower, radius
        lower = radius
    return lower, None


def survey(tracer, receipt, *, azimuths=16, radial_tolerance=.01, angular_tolerance_deg=.1,
           cone_mrad=1., refinements=None):
    """Measure a centred field with a calibrated ProjectorTransport and solve_projector receipt.

    Launch zero mechanical slope chief rays at the reference energy. Sample the inscribed
    sensor circle in nominal image coordinates and refine both first failures. A transmitted
    ring requires every ray to reach the active detector. A usable ring also requires every
    polar position to agree with the requested magnification and common image direction.
    Diameters in specimen micrometres use the last contiguous passing sample. An absent
    upper failure means the test reached the sensor limit. The finite grid cannot certify
    unsampled rays. Four extra directions at both the requested inclination and 30 mrad
    probe vignetting and blur independently of the chief-ray criterion.
    """
    g = tracer.geometry
    cal = receipt["calibration"]
    if cal["mode"] != "imaging" or g.detector != "camera" or g.summary() != receipt["geometry"]:
        raise ValueError("The survey requires the same calibrated imaging camera")
    if refinements is None:
        refinements = 8 if cal["zoom"].get("band") == "SA" else 4
    target = float(cal["target"])
    theta = float(cal["zoom"]["target_rotation_deg"])
    energy = float(cal["energy_ev"])
    positive = [target, energy, g.outer_mm, radial_tolerance, angular_tolerance_deg, cone_mrad]
    if (not np.isfinite([theta, *positive]).all() or min(positive) <= 0.
            or not isinstance(azimuths, int) or azimuths < 4
            or not isinstance(refinements, int) or refinements < 0 or cone_mrad >= 500*np.pi):
        raise ValueError("Invalid field sampling or geometry")
    measured = _axis(receipt["validation"], theta)
    phi = np.arange(azimuths)*2*np.pi/azimuths
    direction = np.column_stack((np.cos(phi), np.sin(phi)))
    ideal = np.exp(1j*(phi + np.radians(theta)))
    rings, centres = {}, {}

    def trace_rings(radii):
        radii = np.array(sorted(set(radii) - rings.keys()), dtype=float)
        if not len(radii):
            return
        states = np.zeros((len(radii), azimuths, 4))
        states[:, :, :2] = (radii[:, None, None]/target)*direction
        paths = tracer.trace(states.reshape(-1, 4), energy, keep=0, check_turns=True)
        for i, radius in enumerate(radii):
            part = slice(i*azimuths, (i+1)*azimuths)
            hit = paths.hit[part]
            record = _census(g, paths.stop_index[part], paths.stop_z_mm[part], hit)
            centres[radius] = paths.final_mm[part]
            radial = angular = None
            if hit.any():
                x, y = centres[radius][hit].T
                ratio = (x+1j*y)/(radius*ideal[hit])
                if not np.isfinite(ratio).all():
                    raise ValueError("Non-finite camera hit")
                radial = float(np.max(abs(abs(ratio)-1.)))
                angular = float(np.max(abs(np.angle(ratio, deg=True))))
            full = record["hits"] == azimuths
            rings[radius] = dict(record, object_radius_um=float(radius*1000./target),
                                 image_radius_mm=float(radius), transmitted=full,
                                 max_radial_error=radial, max_angle_error_deg=angular,
                                 usable=full and radial <= radial_tolerance and angular <= angular_tolerance_deg)

    # The two explicit radii permit comparisons across magnifications and camera pitches.
    start = min(target*2.5e-8, g.outer_mm*.01)  # 25 pm object radius
    trace_rings([*np.geomspace(start, g.outer_mm, 18), *(r for r in (.2, 2.) if r <= g.outer_mm)])
    for _ in range(refinements):
        ranges = [_bounds(rings, key) for key in ("usable", "transmitted")]
        trace_rings([(lo+hi)/2 for lo, hi in ranges if hi is not None])

    radius, failed = _bounds(rings, "usable")
    transmission, lost = _bounds(rings, "transmitted")
    accepted = [row for r, row in rings.items() if r <= radius]

    def cone_states(at, tilt):
        offsets = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        states = np.empty((azimuths, 4, 4))
        states[:, :, :2] = direction[:, None, :]*(at/target)
        states[:, :, 2:] = offsets*np.tan(tilt*.001)
        return states.reshape(-1, 4)

    def probe_rim(tilt):
        if not radius:
            return None
        paths = tracer.trace(cone_states(radius, tilt), energy, keep=0, check_turns=True)
        cone = _census(g, paths.stop_index, paths.stop_z_mm, paths.hit)
        delta = paths.final_mm[paths.hit] - centres[radius].repeat(4, axis=0)[paths.hit]
        cone.update(cone_mrad=tilt, max_offset_nm=(
            float(np.linalg.norm(delta, axis=1).max()*1.e6/target) if len(delta) else None))
        return cone

    normal = probe_rim(30.)
    # Separate vignetting of the 30 mrad pencil from field distortion. Bracket
    # the first loss at interior rings before tightening the lower bound.
    clear = 0.
    if normal:
        interior = np.array([0., .25, .5, .75])*radius
        states = np.vstack([cone_states(r, 30.) for r in interior])
        passed = tracer.trace(states, energy, keep=0, check_turns=True).hit.reshape(len(interior), -1).all(axis=1)
        for r, ok in zip([*interior, radius], [*passed, normal["hits"] == normal["rays"]]):
            if not ok:
                for _ in range(refinements if r > 0. else 0):
                    mid = .5*(clear+r)
                    if tracer.trace(cone_states(mid, 30.), energy, keep=0, check_turns=True).hit.all():
                        clear = mid
                    else:
                        r = mid
                break
            clear = r

    return dict(schema="fem-zoom-survey-v1", target=target, target_rotation_deg=theta, **measured,
                energy_ev=energy, azimuths=azimuths, radial_tolerance=radial_tolerance,
                angular_tolerance_deg=angular_tolerance_deg, sensor_half_width_mm=g.outer_mm,
                effective_diameter_um=float(2000.*radius/target),
                transmitted_diameter_um=float(2000.*transmission/target),
                effective_image_radius_mm=float(radius), transmitted_image_radius_mm=float(transmission),
                first_unusable_image_radius_mm=failed, first_loss_image_radius_mm=lost,
                max_radial_error=max((r["max_radial_error"] for r in accepted), default=None),
                max_angle_error_deg=max((r["max_angle_error_deg"] for r in accepted), default=None),
                chief_rays=len(rings)*azimuths, rings=[rings[r] for r in sorted(rings)],
                rim_cone=probe_rim(cone_mrad), normal_cone=normal,
                clear_30mrad_diameter_um=float(2000.*clear/target),
                scope="Sampled centred diameters at reference energy, zero mechanical slope. "
                      "Nominal image radii. Polar errors for hits only. First failure bounds the field. "
                      "Rim cone offsets relative to chief rays are a separate geometric check.")
