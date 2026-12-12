"""Cold side-entry retraction envelope and two exploratory alpha poses, in module mm."""
from dataclasses import replace
import math

from temsim.cad.assembly_step import find_overlaps
from temsim.cad.catalog import posed_solids
from temsim.cad.geometry import box, transformed
from temsim.cad.stage_holder import _x_tube


_FIXED = ("sample_stage", "objective_upper_pole", "objective_lower_pole", "objective_lens_housing",
          "objective_lens_yoke", "objective_aperture", "eds_detector_system")
_OPTIONAL = ("objective_yoke_bridge", "objective_upper_electronics_sleeve",
             "objective_lower_electronics_sleeve", "objective_pole_sleeves",
             "objective_end_plates", "objective_return_plates", "objective_inner_tubes")
_ANGLES = (-30., 30.)


def _swept(holder, parts, travel):
    """Enclose every translated tip. Round sections sweep exact cylinders."""
    z = holder["local_center_z_mm"]
    width = holder["holder_tip_width_mm"]
    start, end = -width/2, holder["holder_tip_end_x_mm"] + travel
    envelope = box(((start+end)/2, 0., z), (end-start, width, holder["holder_tip_thickness_mm"]))
    yield replace(parts["tip"], region="tip_envelope", shape=envelope)
    for name in ("shaft", "handle"):
        shape = _x_tube(holder[f"holder_{name}_start_x_mm"], holder[f"holder_{name}_end_x_mm"] + travel,
                        0., holder[f"holder_{name}_diameter_mm"]/2, z)
        yield replace(parts[name], shape=shape)


def _sweep_check(holder, parts, travel, fixed):
    keys = list(fixed)
    obstacles = tuple(s for group in fixed.values() for s in group)
    overlaps = find_overlaps(_swept(holder, parts, travel), against=obstacles)
    # An occupied corner of the bounding box alone cannot establish tip contact.
    status = "pass"
    if overlaps:
        status = "review"
        if any(not o["pair"][0].startswith("sample_holder/tip_envelope") for o in overlaps):
            status = "error"
    detail = (f"Continuous +X retraction from 0 to {travel:g} mm at zero tilt against {len(obstacles)} "
              f"fixed solids. {len(overlaps)} positive-volume intersections. "
              "The tip box is conservative. Shaft and handle sweeps are cylindrical.")
    return dict(key="sample_holder", check="holder_retraction_sweep", status=status, detail=detail,
                value_mm=travel, retraction_mm=[0., travel], fixed_solid_count=len(obstacles),
                fixed_keys=keys, overlaps=overlaps)


def _tilt(tip, z, angle):
    """Rotate the inserted, bored and counterbored tip about the holder centreline."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    rotation = ((1., 0., 0.), (0., c, -s), (0., s, c))
    shape = transformed(tip.shape, rotation=rotation, offset=(0., z*s, z*(1-c)))
    return replace(tip, region=f"tip_alpha_{angle:+g}", shape=shape)


def _alpha_check(holder, tip, aperture):
    z = holder["local_center_z_mm"]
    poses = [_tilt(tip, z, angle) for angle in _ANGLES]
    overlaps = find_overlaps(poses, against=aperture)
    trials = []
    for angle, pose in zip(_ANGLES, poses, strict=True):
        identity = f"{pose.key}/{pose.region}"
        volume = math.fsum(o["volume_mm3"] for o in overlaps if o["pair"][0].split("#")[0] == identity)
        trials.append(dict(alpha_deg=angle, volume_mm3=volume))

    gap = contact = None
    detail = "The installed aperture has no simple axial box clearance."
    if len(aperture) == 1 and aperture[0].shape["kind"] == "box":
        plate = aperture[0].shape
        distance = abs(plate["center_mm"][2] - z) - plate["size_mm"][2]/2
        h, w = holder["holder_tip_thickness_mm"]/2, holder["holder_tip_width_mm"]/2
        gap = round(distance - h, 9)
        detail = f"Inserted tip to aperture axial gap {gap:g} mm."
        # First root of h*cos(alpha) + w*sin(alpha) = distance, on the rising branch.
        radius = math.hypot(h, w)
        if distance <= radius:
            contact = 0. if distance <= h else math.degrees(math.asin(distance/radius) - math.atan2(h, w))
            detail += f" The tip envelope reaches the aperture plane at |alpha| = {contact:.3f} deg."
    detail += " Inserted tip / aperture intersections at " + ", ".join(
        f"{t['alpha_deg']:+g} deg = {t['volume_mm3']:.6f} mm³" for t in trials)
    detail += ". Exploratory +X-axis rotations only. No operating tilt limit is established."
    return dict(key="sample_holder", check="holder_alpha_trial", status="review", detail=detail,
                value_mm=gap, envelope_contact_deg=contact, trial_angles_deg=list(_ANGLES), trials=trials)


def travel_checks(rows):
    """Check the full stroke independently of the saved slider position, without edits."""
    holder = rows["sample_holder"]
    stage = rows["sample_stage"]
    if any(p["holder_insertion_axis"] != "x" or p["holder_insertion_direction"] != -1 for p in (holder, stage)):
        raise ValueError("The holder and stage must use the +X side-entry port")
    travel = holder["holder_maximum_retraction_mm"]
    if not math.isfinite(travel) or travel < 0:
        raise ValueError("Expected a finite nonnegative maximum holder retraction")
    inserted = dict(holder, holder_retraction_mm=0.)
    parts = {s.region: s for s in posed_solids(inserted, rows)}
    if (set(parts) != {"tip", "shaft", "handle"} or parts["tip"].shape["kind"] != "difference"
            or holder.get("model_3d")):
        raise ValueError("The analytic sweep requires the native holder at its nominal pose")
    keys = (*_FIXED, *(k for k in _OPTIONAL if k in rows))
    fixed = {k: tuple(posed_solids(rows[k], rows)) for k in keys}
    for key, specs in fixed.items():
        if not specs:
            raise ValueError(f"No fixed material for holder travel check against {key}")
    return [_sweep_check(holder, parts, travel, fixed),
            _alpha_check(holder, parts["tip"], fixed["objective_aperture"])]
