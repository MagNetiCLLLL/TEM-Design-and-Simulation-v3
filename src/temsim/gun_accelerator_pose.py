"""Place the edited accelerator solids in the axial field and transport frames."""
import math


def accelerator_axial_offset_mm(part):
    """Return the axial CAD translation for the native coaxial accelerator."""
    model = part.get("model_3d")
    if not part.get("accelerator_guard_geometry") or not model:
        return 0.0
    if model.get("base", {}).get("kind", "existing") != "existing" or model.get("features"):
        raise ValueError("The accelerator field requires its annular electrode and sleeve geometry. "
                         "Imported bases and CAD cuts need a field solve on the edited solid.")
    pose = model.get("transform", {})
    dx, dy, dz = map(float, pose.get("offset_mm", (0, 0, 0)))
    rx, ry, rz = map(float, pose.get("rotation_deg", (0, 0, 0)))
    sx, sy = map(float, pose.get("scale_xy", (1, 1)))
    if not all(math.isfinite(v) for v in (dx, dy, dz, rx, ry, rz, sx, sy)):
        raise ValueError("The accelerator CAD transform must be finite.")
    if dx or dy or math.remainder(rx, 360) or math.remainder(ry, 360):
        raise ValueError("A transversely displaced or tilted accelerator requires a 3D electrostatic "
                         "solve. The installed axial field supports a translation along z and a rotation about z.")
    if sx != 1 or sy != 1:
        raise ValueError("Set the physical accelerator radii and diameters to change its field geometry. "
                         "The axial field does not support CAD display scale factors.")
    return dz
