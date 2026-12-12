"""First-order conjugate-plane relations of the probe corrector.

The relations are declared in ``configs/operating_modes/corrector_conjugacy.toml``.
They are measured with paraxial principal rays: nominal, zero-loss rays
launched at a source plane about the optical axis. They are not
particle-bundle crossovers (see ``optics/relative_crossovers.py``).

Every calculation goes through a ``tracer`` callable, so each calculation
method supplies its own fields and nothing is shared between methods::

    tracer(z_start_mm, initial) -> (z_mm, xy_m, end)

``initial`` holds rows of (x_m, y_m, tx_rad, ty_rad) at ``z_start_mm``;
``z_mm`` are the recorded planes from the start to the specimen upper surface,
``xy_m`` has shape (rays, planes, 2) and ``end`` the (rays, 4) state at the
specimen surface. Slopes are mechanical dx/dz and dy/dz.
"""
from __future__ import annotations

import math
import tomllib

import numpy as np

from temsim.paths import OPERATING_MODE_CONFIG_ROOT

POSITION_STEP_M = 1.0e-6
ANGLE_STEP_RAD = 1.0e-5
# An image is a local minimum of ||B|| (position per unit start angle) whose
# value is below this fraction of the largest ||B|| in the searched interval.
IMAGE_RELATIVE_RESIDUAL = 0.05


def load_definitions(column="feg_c3_probe_corrector"):
    path = OPERATING_MODE_CONFIG_ROOT / "corrector_conjugacy.toml"
    with path.open("rb") as stream:
        document = tomllib.load(stream)
    if document.get("schema") != "probe-corrector-conjugacy-v1":
        raise ValueError(f"{path}: unsupported conjugacy schema")
    return document[column]


def component_plane_mm(key, column_module="column/C3_ProbeCorrector.toml"):
    """Installed optical reference plane, measured from the tip (mm)."""
    from temsim import module_manifest
    origin = module_manifest.port_z_mm("gun/FEG.toml", "exit")
    return float(origin + module_manifest.part_data(column_module, key)["optical_reference_local_z_mm"])


def principal_maps(tracer, z_start_mm):
    """Linear maps from the start-plane state to every recorded plane.

    Returns z_mm, P with shape (planes, 2, 4) mapping (x, y, tx, ty) at the
    start to (x, y) downstream, and the (4, 4) map to the specimen state.
    """
    return _principal_differences(tracer, z_start_mm)[:3]


def _principal_differences(tracer, z_start_mm):
    """Cancel even-order deflection and retain the discrepancy between one-sided angle derivatives."""
    steps = np.array([POSITION_STEP_M, POSITION_STEP_M, ANGLE_STEP_RAD, ANGLE_STEP_RAD])
    initial = np.vstack((np.zeros((1, 4)), np.diag(steps), -np.diag(steps)))
    z, xy, end = tracer(z_start_mm, initial)
    xy = np.asarray(xy, float)
    end = np.asarray(end, float)
    if not (np.isfinite(xy).all() and np.isfinite(end).all()):
        raise ValueError(f"A principal ray from {z_start_mm:.3f} mm left the traced field")
    positions = (xy[1:5] - xy[5:]) / (2 * steps[:, None, None])  # (4, planes, 2)
    maps = np.transpose(positions, (1, 2, 0))                     # (planes, 2, 4)
    specimen = ((end[1:5] - end[5:]) / (2 * steps[:, None])).T    # (4, 4)
    difference = (xy[3:5] + xy[7:9] - 2 * xy[0]) / ANGLE_STEP_RAD
    return np.asarray(z, float), maps, specimen, difference.transpose(1, 2, 0)


def _parabola_vertex(x, y):
    """Vertex of the parabola through three points; the middle x if degenerate."""
    (x0, x1, x2), (y0, y1, y2) = x, y
    denominator = (x0 - x1) * (x0 - x2) * (x1 - x2)
    a = (x2 * (y1 - y0) + x1 * (y0 - y2) + x0 * (y2 - y1)) / denominator
    b = (x2 * x2 * (y0 - y1) + x1 * x1 * (y2 - y0) + x0 * x0 * (y1 - y2)) / denominator
    if a <= 0:
        return float(x1)
    return float(min(max(-b / (2 * a), x0), x2))


def _local_minima(values):
    return [i for i in range(1, len(values) - 1) if values[i] <= values[i - 1] and values[i] < values[i + 1]]


def _interpolate(z, maps, at):
    i = int(np.clip(np.searchsorted(z, at) - 1, 0, len(z) - 2))
    f = (at - z[i]) / (z[i + 1] - z[i])
    return (1 - f) * maps[i] + f * maps[i + 1]


def _magnification(a):
    u, s, vt = np.linalg.svd(a)
    rotation = u @ vt
    det = float(np.linalg.det(a))
    # Object and image axes of the larger stretch, modulo pi. At equal
    # magnification a principal axis is arbitrary, even with Larmor rotation.
    object_axis = image_axis = None
    if s[0] - s[1] > 64 * np.finfo(float).eps * s[0]:
        object_axis = math.atan2(vt[0, 1], vt[0, 0]) % math.pi
        image_axis = math.atan2(u[1, 0], u[0, 0]) % math.pi
    return dict(magnification_magnitude=math.sqrt(abs(det)),
                principal_magnifications=[float(v) for v in s],
                major_object_axis_rad=object_axis, major_image_axis_rad=image_axis,
                rotation_rad=float(math.atan2(rotation[1, 0], rotation[0, 0])),
                determinant=det)


def _line_foci(z, b):
    """Rank losses of the piecewise-linear angle map within one image basin.

    A line focus is a zero of det(B), not a minimum of the larger sorted
    singular value. Both roots can lie in the same grid interval. A round
    point image has a double root. A nonsingular minimum has no line foci.
    """
    def det(m):
        return m[:, 0, 0] * m[:, 1, 1] - m[:, 0, 1] * m[:, 1, 0]

    delta = np.diff(b, axis=0)
    # det(B_i + t * delta_i) = a*t**2 + h*t + c, 0 <= t <= 1.
    a = det(delta)
    c = det(b)
    # Evaluate the mixed term directly to retain a root close to a grid node.
    u = b[:-1]
    h = (u[:, 0, 0] * delta[:, 1, 1] + u[:, 1, 1] * delta[:, 0, 0]
         - u[:, 0, 1] * delta[:, 1, 0] - u[:, 1, 0] * delta[:, 0, 1])
    # The quadratic is bounded by its three Bernstein coefficients.
    middle = c[:-1] + 0.5 * h
    candidates = (np.minimum(np.minimum(c[:-1], c[1:]), middle) <= 0) & (
        np.maximum(np.maximum(c[:-1], c[1:]), middle) >= 0)
    roots = []
    roundoff = 64 * np.finfo(float).eps * np.max(np.abs(b))
    for j in np.flatnonzero(candidates):
        if a[j] == 0 and h[j] == 0:
            return []  # continuously singular, no isolated pair
        disc = h[j] ** 2 - 4 * a[j] * c[j]
        noise = 64 * np.finfo(float).eps * (h[j] ** 2 + abs(4 * a[j] * c[j]))
        if disc < -noise:
            # A round point image can miss the exact zero by interpolation roundoff.
            t = -0.5 * h[j] / a[j]
            if np.linalg.norm(b[j] + t * delta[j]) > roundoff:
                continue
            positions = [t, t]
        elif a[j] == 0:
            positions = [-c[j] / h[j]]
        elif abs(disc) <= noise:
            positions = [-0.5 * h[j] / a[j]] * 2
        else:
            q = -0.5 * (h[j] + math.copysign(math.sqrt(disc), h[j]))
            positions = [q / a[j], c[j] / q]
        for t in positions:
            if c[j + 1] == 0 and abs(t - 1) <= 64 * np.finfo(float).eps:
                t = 1.0  # assign a shared node to its following interval
            if 0 <= t < 1 or (j == len(a) - 1 and t == 1):
                roots.append(float(z[j] + t * (z[j + 1] - z[j])))
    return sorted(roots)


def images_of_plane(tracer, z_start_mm, z_stop_mm):
    """First-order images of the start plane between the start and z_stop_mm."""
    z, maps, _, difference = _principal_differences(tracer, z_start_mm)
    keep = (z > z_start_mm) & (z < z_stop_mm)
    z, maps, difference = z[keep], maps[keep], difference[keep]
    if len(z) < 3:
        raise ValueError("Too few recorded planes to search for an image")
    b = maps[:, :, 2:]
    norm = np.linalg.norm(b, axis=(1, 2))
    scale = float(norm.max())
    peaks = np.array([0, *_local_minima(-norm), len(z) - 1])
    images = []
    for i in _local_minima(norm):
        at = _parabola_vertex(z[i - 1:i + 2], norm[i - 1:i + 2] ** 2)
        local = _interpolate(z, maps, at)
        residual = float(np.linalg.norm(local[:, 2:]))
        if residual > IMAGE_RELATIVE_RESIDUAL * scale:
            continue
        # Adjacent maxima delimit this image independently of local grid pitch.
        k = np.searchsorted(peaks, i)
        lo, hi = peaks[k - 1], peaks[k] + 1
        line_foci = _line_foci(z[lo:hi], b[lo:hi])
        split = line_foci[1] - line_foci[0] if len(line_foci) == 2 else None
        images.append(dict(z_mm=at, residual_m_per_rad=residual, relative_residual=residual / scale,
                           line_foci_mm=line_foci, line_focus_split_mm=split,
                           one_sided_difference_m_per_rad=float(np.linalg.norm(_interpolate(z, difference, at))),
                           **_magnification(local[:, :2])))
    return images


def source_relay_diagnostic(tracer, specimen_mm):
    """Locate the image of the transfer-doublet midpoint near virtual DP12.

    This is an independent source-image check. A design reference alone does
    not supply a tolerance or the calibrated scan-coil pivot of an instrument.
    """
    midpoint = .5 * (component_plane_mm("probe_tl22_lens") + component_plane_mm("probe_tl21_lens"))
    target = component_plane_mm("probe_dp12_scan_deflector")
    lo, hi = component_plane_mm("probe_tl12_lens"), component_plane_mm("mini_condenser")
    if not midpoint < lo < target < hi < specimen_mm:
        raise ValueError("Invalid transfer-doublet, TL12, virtual DP12 or Mini reference plane order")
    images = [image for image in images_of_plane(tracer, midpoint, specimen_mm)
              if lo < image["z_mm"] < hi]
    image = min(images, key=lambda row: abs(row["z_mm"] - target), default=None)
    return dict(source="TL22/TL21 midpoint", source_plane_mm=midpoint,
                target="virtual DP12", target_plane_mm=target,
                search_interval_mm=[lo, hi], image=image,
                plane_offset_mm=None if image is None else image["z_mm"] - target,
                qualification="Diagnostic only. No calibrated DP12 offset tolerance is assumed.")


def radial_coma(tracer, pivot_mm, semi_angle_rad, tilt_rad, azimuths=16):
    """Coma of a probe focused on the specimen and tilted about pivot_mm.

    Aperture rays are placed so they meet on the axis at the specimen to first
    order. Every slope at the pivot is changed by +/-tilt along x; the part of
    the landing that is odd in the tilt is fitted in the complex specimen angle
    w as c0 + c1 w + c2 conj(w) + p |w|^2 + q w^2 + s conj(w)^2. The radial
    (isotropic) coma is Re(p)/tilt; Im(p)/tilt is the anisotropic part.
    """
    _, _, m = principal_maps(tracer, pivot_mm)
    phi = np.arange(azimuths) * 2 * np.pi / azimuths
    w = np.concatenate([[0j], *(f * semi_angle_rad * np.exp(1j * phi) for f in (0.5, 1.0))])
    # Back-propagate the complete specimen state (0, 0, tx, ty).
    # At a conjugate pivot B can be singular even for a regular full map.
    target = np.zeros((4, len(w)))
    target[2:] = w.real, w.imag
    focused = np.linalg.solve(m, target).T
    landings = []
    for sign in (1.0, -1.0):
        initial = focused.copy()
        initial[:, 2] += sign * tilt_rad
        _, _, end = tracer(pivot_mm, initial)
        end = np.asarray(end, float)
        if not np.isfinite(end).all():
            raise ValueError(f"A coma ray from {pivot_mm:.3f} mm left the traced field")
        landings.append(end[:, 0] + 1j * end[:, 1])
    odd = (landings[0] - landings[1]) / 2
    basis = np.column_stack((np.ones_like(w), w, w.conj(), abs(w) ** 2, w * w, w.conj() ** 2))
    coefficients, *_ = np.linalg.lstsq(basis, odd, rcond=None)
    p = coefficients[3] / tilt_rad
    return dict(pivot_mm=float(pivot_mm), radial_m_per_rad3=float(p.real),
                anisotropic_m_per_rad3=float(p.imag),
                fit_rms_m=float(np.sqrt(np.mean(abs(basis @ coefficients - odd) ** 2))))


def coma_free_planes(tracer, lo_mm, hi_mm, semi_angle_rad, tilt_rad, step_mm=5.0):
    """Pivots between lo_mm and hi_mm where the radial coma changes sign."""
    from scipy.optimize import brentq
    pivots = np.unique(np.r_[np.arange(lo_mm, hi_mm, step_mm), hi_mm])
    scan = [radial_coma(tracer, z, semi_angle_rad, tilt_rad) for z in pivots]
    values = [row["radial_m_per_rad3"] for row in scan]
    # Sign changes of round-off (e.g. pivots behind every aberrating field) are not planes.
    noise = 1e-6 * max(abs(v) for v in values)
    zeros = []
    for (z0, v0), (z1, v1) in zip(zip(pivots, values), zip(pivots[1:], values[1:])):
        if max(abs(v0), abs(v1)) <= noise:
            continue
        if v0 == 0 or v0 * v1 < 0:
            root = z0 if v0 == 0 else brentq(
                lambda z: radial_coma(tracer, z, semi_angle_rad, tilt_rad)["radial_m_per_rad3"],
                z0, z1, xtol=1e-3)
            zeros.append(float(root))
    return zeros, scan


def evaluate(tracer, specimen_mm, definitions=None):
    """Check every declared relation; returns a JSON-ready report."""
    definitions = definitions or load_definitions()
    report = dict(schema="probe-corrector-conjugacy-report-v1",
                  method="Symmetric principal-ray differences. Images minimise the norm of the position-per-angle block B.",
                  position_step_m=POSITION_STEP_M, angle_step_rad=ANGLE_STEP_RAD,
                  diagnostics="Line foci are det(B) zeros. Split is given only for two roots. The one-sided difference "
                              "is the Frobenius norm of the forward minus backward B estimate at the image. "
                              "These diagnostics and principal magnifications do not set pass/fail criteria.")
    relations = {}

    rule = definitions["hp2_to_hp1"]
    source, target = component_plane_mm(rule["source_component"]), component_plane_mm(rule["target_component"])
    images = images_of_plane(tracer, source, specimen_mm)
    row = dict(source_plane_mm=source, target_plane_mm=target, images=images)
    if not images:
        row.update(status="FAIL", message="HP2 has no first-order image before the specimen.")
    else:
        image = min(images, key=lambda item: abs(item["z_mm"] - target))
        offset = image["z_mm"] - target
        magnitude_error = image["magnification_magnitude"] - rule["magnification_magnitude"]
        ok = abs(offset) <= rule["plane_tolerance_mm"] and abs(magnitude_error) <= rule["magnification_tolerance"]
        row.update(image=image, plane_offset_mm=offset, magnification_error=magnitude_error,
                   status="PASS" if ok else "FAIL")
    relations["hp2_to_hp1"] = row

    rule = definitions["hp1_to_coma_free"]
    source = component_plane_mm(rule["source_component"])
    lo = component_plane_mm(rule["search_from_component"])
    hi = specimen_mm + rule["search_to_specimen_offset_mm"]
    images = images_of_plane(tracer, source, specimen_mm)
    zeros, scan = coma_free_planes(tracer, lo, hi, rule["probe_semi_angle_mrad"] * 1e-3, rule["tilt_mrad"] * 1e-3)
    row = dict(source_plane_mm=source, images=images, coma_free_planes_mm=zeros, coma_scan=scan,
               probe_semi_angle_mrad=rule["probe_semi_angle_mrad"], tilt_mrad=rule["tilt_mrad"],
               search_interval_mm=[lo, hi])
    candidates = [(i, z) for i in images for z in zeros]
    if not candidates:
        row.update(status="FAIL", message="No HP1 image or no radial coma-free plane in the searched interval.")
    else:
        image, plane = min(candidates, key=lambda pair: abs(pair[0]["z_mm"] - pair[1]))
        offset = image["z_mm"] - plane
        row.update(image=image, coma_free_plane_mm=plane, plane_offset_mm=offset,
                   status="PASS" if abs(offset) <= rule["plane_tolerance_mm"] else "FAIL")
    relations["hp1_to_coma_free"] = row
    report["relations"] = relations
    report["status"] = "PASS" if all(r["status"] == "PASS" for r in relations.values()) else "FAIL"
    return report
