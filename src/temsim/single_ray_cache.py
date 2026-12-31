"""Session-local single-electron history and validated, display-only interpolation."""

from collections import OrderedDict
from copy import deepcopy
from math import isfinite

import numpy as np


def _bore_margin(xyz, lo, hi, radius, offset=(0., 0.)):
    """Minimum radial clearance of the polyline inside a cylindrical slab."""
    z = xyz[:, 2]
    lo, hi = max(lo, z[0]), min(hi, z[-1])
    if hi < lo:
        return np.inf
    a, b = np.searchsorted(z, [lo, hi])
    part = xyz[max(0, a - 1):b + 1]
    x, y, w = part.T
    rho = np.hypot(np.interp((lo, hi), w, x) - offset[0],
                   np.interp((lo, hi), w, y) - offset[1])
    r = np.max(np.hypot(*(xyz[a:b, :2] - offset).T), initial=0.)
    return float(radius - max(r, rho.max()))


def _receiver_gap(xy, shape, inner, outer):
    r = max(abs(xy)) if shape == "square" else np.hypot(*xy)
    return float(min(abs(outer-r), abs(inner-r) if inner else np.inf))


def editor_clearance(state, xyz, info):
    """Conservatively veto interpolation near a gun bore, plate or recording edge."""
    from temsim.extractor_geometry import ExtractorContour
    from temsim.physics.potential_geometry import capture_potential_geometry
    from temsim.physics.unified_particle_contacts import compile_contact_geometry

    if state.energy_filter.enabled or np.any(np.diff(xyz[:, 2]) < 0):
        return 0.
    gun = state.electron_gun
    try:
        geometry = capture_potential_geometry(state, gun.exit_plane_z_mm*.001, xyz[-1, 2]*.001)
        contacts = compile_contact_geometry(geometry)
    except (ValueError, TypeError):
        return 0.
    if not contacts.native.all():
        return 0.
    gaps = [_bore_margin(xyz, lo*1000, hi*1000, rad, pos[:2])
            for lo, hi, rad, pos in zip(contacts.axial_lower_m, contacts.axial_upper_m,
                                        contacts.radii_mm, contacts.origins_mm)]
    for component in gun.bore_components:
        annuli = getattr(component, "_outer_annuli", ())
        if annuli:
            gaps.extend(_bore_margin(xyz, row.start_mm, row.stop_mm, row.inner_radius_mm) for row in annuli)
        elif component is gun.extractor:
            gaps.extend(_bore_margin(xyz, a, b, radius)
                        for a, b, radius, _ in ExtractorContour.from_component(component).annuli_mm)
        else:
            mid = component.mechanical_center_from_tip_mm
            half = .5*component.mechanical_length_mm
            gaps.append(_bore_margin(xyz, mid-half, mid+half, .5*component.mechanical_clear_bore_diameter_mm))
    for plate in state.apertures:
        if plate.enabled and getattr(plate, "installed", True) and getattr(plate, "inserted", True):
            half = .5*getattr(plate, "plate_thickness_mm", 0.)
            gaps.append(_bore_margin(xyz, plate.z_mm-half, plate.z_mm+half, plate.radius_mm,
                                     (plate.offset_x_mm, plate.offset_y_mm)))
    info["receiver_margins_mm"] = []
    for p in state.recording_planes:
        if p.inserted and p.z_mm <= xyz[-1, 2]+1.e-7:
            xy = np.array([np.interp(p.z_mm, xyz[:, 2], xyz[:, j]) for j in range(2)])
            xy -= [getattr(p, "centre_offset_x_mm", 0.), getattr(p, "centre_offset_y_mm", 0.)]
            gap = _receiver_gap(xy, p.geometry, .5*p.inner_diameter_mm, .5*p.outer_width_mm)
            gaps.append(gap)
            info["receiver_margins_mm"].append([float(p.z_mm), gap])
    return float(min(gaps, default=0.))


def fem_clearance(profile, receipt, xyz, info):
    """Use the actual foil diameters and installed projector bores in millimetres."""
    from temsim.fem.profiles import input_file, load_profile
    from temsim.module_manifest import read_document

    if np.any(np.diff(xyz[:, 2]) < 0):
        return 0.
    request = load_profile(input_file(profile, "electrodes"))["request"]
    geometry = receipt["geometry"]
    gaps = []
    for ring in [*request["rings"], *request["grounded_liner"]]:
        if ring["start_m"]*1000 >= geometry["sample_z_mm"]:
            continue
        radius = ring["inner_m"]*1000
        if ring["key"] == "condenser_aperture_2" and "foil_diameter_um" in info:
            radius = info["foil_diameter_um"]*.0005
        if ring["key"] == "C1_aperture" and "c1_diameter_um" in info:
            radius = info["c1_diameter_um"]*.0005
        gaps.append(_bore_margin(xyz, ring["start_m"]*1000, ring["stop_m"]*1000, radius))
    for s in geometry["stops"]:
        end = s["end_mm"]
        if end == geometry["detector_z_mm"] and s["key"] in ("grounded_liner", "camera_adapter"):
            end = xyz[-1, 2]
        gaps.append(_bore_margin(xyz, s["start_mm"], end, s["radius_mm"]))
    if geometry["detector"] == info["detector"]:
        inner, outer = geometry["inner_mm"], geometry["outer_mm"]
    else:
        parts = read_document(input_file(profile, "recording_manifest"))["parts"]
        part = next(p for p in parts if p["key"] == info["detector"])
        inner, outer = .5*part["inner_diameter_mm"], .5*part["outer_width_mm"]
    shape = "square" if info["detector"] == "camera" else "round"
    gaps.append(_receiver_gap(xyz[-1, :2], shape, inner, outer))
    info["receiver_margins_mm"] = [[float(xyz[-1, 2]), gaps[-1]]]
    return float(min(gaps))

# Only interpolate a short line with all four other controls held fixed. The
# limits are widths of the whole validation stencil in the panel's native units.
_SPANS = dict(x_nm=.25, y_nm=.25, energy_ev=.10, polar_deg=.5, azimuth_deg=5.)
_MARGIN_MM = .002
_MAX_ERROR_MM = .0005
_MAX_SPECIMEN_ERROR_MM = 2.e-7


def _coordinates(launch):
    values = tuple(float(launch[k]) for k in _SPANS)
    if not all(map(isfinite, values)):
        raise ValueError("Non-finite single-electron controls")
    return values


def _safe(info):
    gap = info.get("clearance_mm", 0.)
    return (info.get("outcome") == "detected" and info.get("sample") == "vacuum"
            and info.get("sample_reached") and info.get("specimen_z_mm") is not None
            and not info.get("energy_loss_ev")
            and not info.get("scattering") and not info.get("interaction")
            and gap is not None and isfinite(gap) and gap > _MARGIN_MM)


def _xy_at(points, z):
    if np.array_equal(points[:, 2], z):
        return points[:, :2]
    return np.column_stack([np.interp(z, points[:, 2], points[:, i]) for i in (0, 1)])


def _preview(rows, launch, field):
    (a, p, left), (b, q, centre), (c, r, right) = rows
    info = (left, centre, right)
    if not all(_safe(v) for v in info):
        return None
    for k in ("detector", "component", "specimen_z_mm", "landmarks", "field_sha256"):
        if left.get(k) != centre.get(k) or left.get(k) != right.get(k):
            return None
    z = q[:, 2]
    if any(len(x) < 2 or x[-1, 2] != z[-1] or np.any(np.diff(x[:, 2]) < 0)
           for x in (p, q, r)):
        return None
    # Gun integration uses different clocks for different emissions. Validate
    # the middle path in physical z, never by pairing equal integration indices.
    u, v, w = _xy_at(p, z), q[:, :2], _xy_at(r, z)
    error = np.hypot(*(v - (u + (w-u)*((b-a)/(c-a)))).T)
    peak = float(error.max())
    sample_z = centre["specimen_z_mm"]
    i = int(np.argmin(abs(z-sample_z)))
    gap = min(row["clearance_mm"] for row in info)
    if (abs(z[i]-sample_z) > 1.e-6 or peak > min(_MAX_ERROR_MM, gap*.1)
            or error[i] > _MAX_SPECIMEN_ERROR_MM):
        return None

    # Retain the nearer pair's convex envelope. Never extrapolate a coordinate
    # across an edge, even if a higher-order fit would predict overshoot.
    target = launch[field]
    j = 0 if target < b else 1
    fraction = (target-rows[j][0])/(rows[j+1][0]-rows[j][0])
    l, h = (u, v) if not j else (v, w)
    # A receiver may have a central hole or be missed by both rays on
    # opposite sides. Bound the entire segment by the known nearest edge.
    for plane, clearance in info[j].get("receiver_margins_mm", ()):
        delta = [np.interp(plane, z, l[:, k])-np.interp(plane, z, h[:, k]) for k in (0, 1)]
        if np.hypot(*delta) + peak + _MARGIN_MM >= clearance:
            return None
    path = q.copy()
    path[:, :2] = l + (h-l)*fraction
    path[0] = rows[j][1][0] + (rows[j+1][1][0]-rows[j][1][0])*fraction
    if path[0, 2] >= path[1, 2]:
        return None
    meta = deepcopy(centre)
    for key in ("request_sha256", "specimen_exit_slope_xy", "specimen_slope_xy",
                "reused_segments", "clearance_mm", "receiver_margins_mm"):
        meta.pop(key, None)
    low, high = info[j]["final_energy_ev"], info[j+1]["final_energy_ev"]
    meta.update(emission=dict(launch), initial_energy_ev=launch["energy_ev"],
                final_energy_ev=low+(high-low)*fraction, cache_kind="interpolated",
                preview_only=True, validation_mm=peak, validation_sample_mm=float(error[i]),
                interpolation_axis=field, interpolation_controls=[a, b, c])
    return path, meta


class SingleRayCache:
    """Bounded LRU of exact histories. The caller supplies a complete column identity."""

    def __init__(self, max_entries=192, max_bytes=128 << 20):
        if max_entries < 1 or max_bytes < 1:
            raise ValueError("Positive single-electron history limits required")
        self._entries = OrderedDict()
        self._limit, self._budget = max_entries, max_bytes
        self._size = 0

    def clear(self):
        self._entries.clear()
        self._size = 0

    def put(self, key, launch, xyz, info):
        if info.get("emission", launch) != launch:
            raise ValueError("Mismatched single-electron emission parameters")
        if info.get("preview_only") or info.get("cache_kind") == "interpolated":
            return
        path = np.asarray(xyz, dtype=np.float64)
        if path.ndim != 2 or path.shape[1] != 3 or not len(path) or not np.isfinite(path).all():
            raise ValueError("Invalid single-electron trajectory")
        point = key, _coordinates(launch)
        if point in self._entries:
            self._size -= self._entries.pop(point)[0].nbytes
        if path.nbytes > self._budget:
            return
        self._entries[point] = (path.copy(), deepcopy(info))
        self._size += path.nbytes
        while len(self._entries) > self._limit or self._size > self._budget:
            self._size -= self._entries.popitem(last=False)[1][0].nbytes

    def get(self, key, launch, *, allow_interpolation=True):
        target = _coordinates(launch)
        point = key, target
        if point in self._entries:
            path, source = self._entries[point]
            self._entries.move_to_end(point)
            meta = deepcopy(source)
            meta["cache_kind"] = "exact"
            return path.copy(), meta
        if not allow_interpolation:
            return None

        for axis, (field, span) in enumerate(_SPANS.items()):
            x = target[axis]
            line = sorted((v[axis], v) for k, v in self._entries
                          if k == key and abs(x-v[axis]) <= span and v[:axis] == target[:axis]
                          and v[axis+1:] == target[axis+1:])
            if len(line) < 3 or not line[0][0] < x < line[-1][0]:
                continue
            # Never skip a known loss or a change of detector in the stencil.
            i = next(n for n, (val, _) in enumerate(line) if val > x)
            start = max(0, i-2)
            stop = min(len(line), i+2)
            group = line[start:stop]
            branch = self._entries[key, group[0][1]][1].get("component")
            if not all(_safe(self._entries[key, v][1])
                       and self._entries[key, v][1].get("component") == branch for _, v in group):
                return None
            offset = 1 if len(group) == 4 and x-group[0][0] > group[-1][0]-x else 0
            triple = group[offset:offset+3]
            a, b, c = (val for val, _ in triple)
            if c-a > span+1.e-12 or min(b-a, c-b) < .2*(c-a):
                continue
            rows = [(value, *self._entries[key, v]) for value, v in triple]
            result = _preview(rows, launch, field)
            if result is not None:
                for _, v in triple:
                    self._entries.move_to_end((key, v))
            return result
        return None
