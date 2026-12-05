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
    steps = np.array([POSITION_STEP_M, POSITION_STEP_M, ANGLE_STEP_RAD, ANGLE_STEP_RAD])
    initial = np.zeros((5, 4))
    initial[1:] = np.diag(steps)
    z, xy, end = tracer(z_start_mm, initial)
    xy = np.asarray(xy, float)
    end = np.asarray(end, float)
    if not (np.isfinite(xy).all() and np.isfinite(end).all()):
        raise ValueError(f"A principal ray from {z_start_mm:.3f} mm left the traced field")
    positions = (xy[1:] - xy[0]) / steps[:, None, None]          # (4, planes, 2)
    maps = np.transpose(positions, (1, 2, 0))                     # (planes, 2, 4)
    specimen = ((end[1:] - end[0]) / steps[:, None]).T            # (4, 4)
    return np.asarray(z, float), maps, specimen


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
    return dict(magnification_magnitude=math.sqrt(abs(det)),
                principal_magnifications=[float(v) for v in s],
                rotation_rad=float(math.atan2(rotation[1, 0], rotation[0, 0])),
                determinant=det)


def images_of_plane(tracer, z_start_mm, z_stop_mm):
    """First-order images of the start plane between the start and z_stop_mm."""
    z, maps, _ = principal_maps(tracer, z_start_mm)
    keep = (z > z_start_mm) & (z < z_stop_mm)
    z, maps = z[keep], maps[keep]
    if len(z) < 3:
        raise ValueError("Too few recorded planes to search for an image")
    b = maps[:, :, 2:]
    norm = np.linalg.norm(b, axis=(1, 2))
    scale = float(norm.max())
    singular = np.linalg.svd(b, compute_uv=False)                # (planes, 2)
    images = []
    for i in _local_minima(norm):
        at = _parabola_vertex(z[i - 1:i + 2], norm[i - 1:i + 2] ** 2)
        local = _interpolate(z, maps, at)
        residual = float(np.linalg.norm(local[:, 2:]))
        if residual > IMAGE_RELATIVE_RESIDUAL * scale:
            continue
        lo, hi = max(0, i - 400), min(len(z), i + 401)
        line_foci = []
        for k in range(2):
            j = lo + int(np.argmin(singular[lo:hi, k]))
            j = min(max(j, 1), len(z) - 2)
            line_foci.append(_parabola_vertex(z[j - 1:j + 2], singular[j - 1:j + 2, k] ** 2))
        images.append(dict(z_mm=at, residual_m_per_rad=residual, relative_residual=residual / scale,
                           line_foci_mm=sorted(line_foci), **_magnification(local[:, :2])))
    return images


def radial_coma(tracer, pivot_mm, semi_angle_rad, tilt_rad, azimuths=16):
    """Coma of a probe focused on the specimen and tilted about pivot_mm.

    Aperture rays are placed so they meet on the axis at the specimen to first
    order. Every slope at the pivot is changed by +/-tilt along x; the part of
    the landing that is odd in the tilt is fitted in the complex specimen angle
    w as c0 + c1 w + c2 conj(w) + p |w|^2 + q w^2 + s conj(w)^2. The radial
    (isotropic) coma is Re(p)/tilt; Im(p)/tilt is the anisotropic part.
    """
    _, _, m = principal_maps(tracer, pivot_mm)
    a, b, c, d = m[:2, :2], m[:2, 2:], m[2:, :2], m[2:, 2:]
    focus = -np.linalg.solve(b, a)            # start slope that lands on the axis
    angle = c + d @ focus                      # specimen angle per start position
    phi = np.arange(azimuths) * 2 * np.pi / azimuths
    w = np.concatenate([[0j], *(f * semi_angle_rad * np.exp(1j * phi) for f in (0.5, 1.0))])
    target = np.stack((w.real, w.imag), axis=1)
    x = np.linalg.solve(angle, target.T).T
    t = x @ focus.T
    landings = []
    for sign in (1.0, -1.0):
        initial = np.column_stack((x, t + np.array([sign * tilt_rad, 0.0])))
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
                  method="Paraxial principal rays from each source plane; image = minimum of the 2x2 position-per-angle block.")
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
