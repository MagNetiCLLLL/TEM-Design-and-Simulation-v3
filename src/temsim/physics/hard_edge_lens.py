"""Hard-Edge Lens FEM: confine each magnetic lens field to an axial window around its working gap.

The FEM solves the complete magnetic circuit. The exported bore field is then set to
zero outside the union of the excited lenses' windows and across explicit shield
planes. Each window is the lens's working gap (or multipole winding) extended on both
sides by a decay length

    L = ln(1 / eps) * R / j01,

where R is the bore radius at the gap and eps the residual on-axis field fraction left
at the window edge. Source of the decay rate: inside a field-free bore of radius R
bounded by high-permeability walls, the magnetic scalar potential obeys Laplace's
equation with a constant wall potential, and the slowest-decaying separable solution is
J0(j01 r / R) exp(-j01 |z| / R), with j01 = 2.405 the first zero of the Bessel function
J0 (J. D. Jackson, Classical Electrodynamics, 3rd ed., Sec. 3.7-3.8, boundary-value
problems in cylindrical coordinates). For eps = 1e-3 this gives L = 2.87 R. Higher
multipole orders m decay faster (first zero of J_m), so j01 is the conservative choice.

The window and the shield planes are FEM-method parameters. Pole and winding geometry
come from the shared column manifest.

Windowing multiplies the vector potential, not the field (``windowed_field``), so every
exported table stays divergence-free across the window edges.
"""

import math

import numpy as np

# First zero of J0; see the module docstring for the source.
BESSEL_J0_FIRST_ZERO = 2.404825557695773


def decay_length_mm(bore_radius_mm, residual_fraction):
    """Axial length over which the bore field falls to ``residual_fraction`` of its gap value."""
    if not (bore_radius_mm > 0 and 0 < residual_fraction < 1):
        raise ValueError("A hard-edge window needs a positive bore radius and a residual fraction in (0, 1)")
    return math.log(1.0 / residual_fraction) * bore_radius_mm / BESSEL_J0_FIRST_ZERO


def shifted_parts(parts, shift_mm):
    """Copies of manifest parts with every local axial coordinate moved by ``shift_mm``."""
    out = []
    for part in parts:
        row = dict(part)
        for key, value in part.items():
            if key.startswith("local_") and key.endswith("_z_mm") or key == "optical_reference_local_z_mm"                     or key.startswith("mechanical_cartridge_spacer_") and key.endswith("_local_z_mm"):
                row[key] = float(value) + shift_mm
        out.append(row)
    return out


def installed_column_parts(column, recording):
    """Column and recording-system parts in the column-local frame used by the FEM windings."""
    offset = float(column["ports"]["exit"]["local_z_mm"]) - float(recording["ports"]["entrance"]["local_z_mm"])
    return list(column["parts"]) + shifted_parts(recording["parts"], offset)


def _bore_radius(part):
    for key in ("mechanical_bore_diameter_mm", "mechanical_clear_bore_diameter_mm", "bore_diameter_mm",
                "vacuum_inner_diameter_mm"):
        if key in part:
            return float(part[key]) / 2
    return None


def round_lens_gaps(parts):
    """Working gap (local mm) and bore radius (mm) of each round lens in a column manifest.

    A lens with ``<key>_upper_pole`` and ``<key>_lower_pole`` children uses the axial
    space between them. A permeable pole-piece cartridge shared by several lenses
    (``magnetic_lens_keys``) makes its nonmagnetic separator the single working gap of
    all of them. Otherwise ``pole_gap_mm`` is centred on the optical reference plane.
    """
    rows = {p["key"]: p for p in parts}
    gaps = {}
    for p in parts:
        if p.get("mechanical_profile") != "magnetic_lens_assembly":
            continue
        key = p["key"]
        children = [r for r in parts if r.get("parent_key") == key]
        upper = rows.get(key + "_upper_pole") or next((r for r in children if r["key"].endswith("_upper_pole")), None)
        lower = rows.get(key + "_lower_pole") or next((r for r in children if r["key"].endswith("_lower_pole")), None)
        if upper and lower:
            radius = max(_bore_radius(upper), _bore_radius(lower))
            gaps[key] = (float(upper["local_end_z_mm"]), float(lower["local_start_z_mm"]), radius, "pole pieces")
        elif "pole_gap_mm" in p and "optical_reference_local_z_mm" in p:
            centre, half = float(p["optical_reference_local_z_mm"]), float(p["pole_gap_mm"]) / 2
            gaps[key] = (centre - half, centre + half, _bore_radius(p), "pole_gap_mm about the optical reference")
    for p in parts:
        if p.get("mechanical_profile") == "c1_c2_pole_piece_cartridge" and p.get("material_class") == "soft_magnetic":
            poles = [rows[k] for k in p.get("mechanical_cartridge_pole_keys", ()) if k in rows]
            radius = max(_bore_radius(r) for r in poles) if poles else None
            for key in p["magnetic_lens_keys"]:
                gaps[key] = (float(p["mechanical_cartridge_spacer_start_local_z_mm"]),
                             float(p["mechanical_cartridge_spacer_end_local_z_mm"]),
                             radius if radius else gaps[key][2], "shared cartridge separator")
    for key, (lo, hi, radius, _) in gaps.items():
        if not (hi > lo and radius and radius > 0):
            raise ValueError(f"Lens {key} has no positive working gap or bore radius")
    return gaps


def _multipole_bore(parts, name, z_local):
    """Bore radius of a multipole winding: its own part's bore, else the widest bore around it.

    The widest bore gives the longest decay length, so an unmatched winding keeps a
    conservative window.
    """
    owner = [p for p in parts if name.startswith(p["key"]) and _bore_radius(p)]
    if owner:
        return _bore_radius(max(owner, key=lambda p: len(p["key"])))
    radii = [float(p[k]) / 2 for p in parts for k in ("mechanical_clear_bore_diameter_mm", "bore_diameter_mm")
             if k in p and float(p.get("local_start_z_mm", math.inf)) <= z_local <= float(p.get("local_end_z_mm", -math.inf))]
    if not radii:
        raise ValueError(f"No bore is defined at column z = {z_local} mm for winding {name}")
    return max(radii)


def lens_windows(parts, sources, gun_exit_mm, residual_fraction):
    """Windows (mm from the tip) of the excited FEM sources.

    ``sources`` is the FEM winding recipe with ``current_A`` per source. Round sources
    are matched to their manifest lens by key (the part before "/"). Multipole and
    dipole windings use their own axial extent and their own bore (see ``_multipole_bore``).
    """
    gaps = round_lens_gaps(parts)
    windows = []
    for name, row in sources.items():
        if not row.get("current_A"):
            continue
        if row.get("kind") == "round":
            lens = name.split("/")[0]
            if lens not in gaps:
                raise ValueError(f"Excited round lens {name} has no working gap in the column manifest")
            lo, hi, radius, basis = gaps[lens]
        else:
            coils = row.get("coils", ())
            if not coils:
                raise ValueError(f"Excited winding {name} has no coil geometry")
            lo = min(c["center_z_mm"] - c["outer_height_mm"] / 2 for c in coils)
            hi = max(c["center_z_mm"] + c["outer_height_mm"] / 2 for c in coils)
            radius, basis = _multipole_bore(parts, name, (lo + hi) / 2), f"{row.get('kind')} winding extent"
        length = decay_length_mm(radius, residual_fraction)
        windows.append(dict(source=name, basis=basis, gap_from_tip_mm=[gun_exit_mm + lo, gun_exit_mm + hi],
                            bore_radius_mm=radius, decay_length_mm=length,
                            window_from_tip_mm=[gun_exit_mm + lo - length, gun_exit_mm + hi + length]))
    return windows


def window_mask(z_m, windows, shield_planes_mm=(), smoothing_mm=0.0):
    """Axial multiplier in [0, 1]: one inside any window, zero elsewhere.

    With ``smoothing_mm`` > 0 each window edge falls to zero over that length with a
    raised-cosine ramp. A window never crosses a shield plane: it is cut at the first
    plane on either side of its gap, and the cut is always hard.
    """
    shape = np.shape(z_m)
    z = np.atleast_1d(np.asarray(z_m, dtype=float)) * 1000.0
    planes = np.sort(np.asarray(shield_planes_mm, dtype=float))
    if smoothing_mm < 0 or not np.isfinite(smoothing_mm):
        raise ValueError("Hard-edge smoothing must be a finite, non-negative length")
    mask = np.zeros_like(z)
    for w in windows:
        lo, hi = w["window_from_tip_mm"]
        g0, g1 = w["gap_from_tip_mm"]
        left = planes[planes <= g0]
        right = planes[planes >= g1]
        if np.any((planes > g0) & (planes < g1)):
            raise ValueError(f"A shield plane cuts through the working gap of {w['source']}")
        cut_lo = left[-1] if len(left) else -np.inf
        cut_hi = right[0] if len(right) else np.inf
        inside = (z >= lo) & (z <= hi)
        part = inside.astype(float)
        if smoothing_mm > 0:
            distance = np.where(z < lo, lo - z, z - hi)
            ramp = (~inside) & (distance < smoothing_mm)
            part[ramp] = 0.5 * (1 + np.cos(np.pi * distance[ramp] / smoothing_mm))
        part[(z < cut_lo) | (z > cut_hi)] = 0.0
        mask = np.maximum(mask, part)
    return mask.reshape(shape)


def window_support(weights, z_m):
    """Index range [lo, hi) and axial derivative of a sampled window multiplier.

    The range covers every node where the multiplier or its derivative is non-zero, so
    it includes the nodes just outside a hard edge that carry the radial edge field
    added by ``windowed_field``. Returns ``None`` for an empty window.
    """
    weights = np.asarray(weights, dtype=float)
    z = np.asarray(z_m, dtype=float)
    slope = np.gradient(weights, z) if len(z) > 1 else np.zeros_like(weights)
    indices = np.flatnonzero((weights != 0) | (slope != 0))
    if not len(indices):
        return None
    return int(indices[0]), int(indices[-1]) + 1, slope


def windowed_field(values, z_m, radii_m, azimuths_rad, weights):
    """Window one winding's sampled bore field without breaking div B = 0.

    ``values`` has shape (z, r, azimuth, 3) with Cartesian (Bx, By, Bz) on a polar grid
    whose first radius is the axis. Multiplying B by an axial window m(z) alone leaves
    div(m B) = m'(z) Bz: at a hard edge Bz steps to zero with no radial field, which
    breaks Busch's theorem and gives every ray a spurious skew kick. Instead the vector
    potential is windowed, B_w = curl(m A) = m B + m' z_hat x A, in the gauge A_r = 0,
    where A_theta(r, theta) = (1/r) * integral_0^r r' Bz(r', theta) dr'. The added term is
    purely radial, B_r += -m' A_theta, and lives only where m changes. On the sample grid
    m' is the central difference of the sampled window, so the added radial field
    integrates to -A_theta times the window step across a hard edge.

    Returns (lo, hi, field) with field = B_w[lo:hi], or ``None`` for an empty window.
    """
    support = window_support(weights, z_m)
    if support is None:
        return None
    lo, hi, slope = support
    r = np.asarray(radii_m, dtype=float)
    if r[0] != 0 or np.any(np.diff(r) <= 0):
        raise ValueError("Divergence-free windowing needs increasing radii starting on the axis")
    v = np.asarray(values[lo:hi], dtype=float)
    out = v * np.asarray(weights, dtype=float)[lo:hi, None, None, None]
    edge = slope[lo:hi] != 0
    if np.any(edge):
        bz = v[edge, :, :, 2]
        flux = np.zeros_like(bz)  # integral_0^r r' Bz dr' per azimuth (trapezoid)
        rb = r[None, :, None] * bz
        flux[:, 1:] = np.cumsum(0.5 * (rb[:, 1:] + rb[:, :-1]) * np.diff(r)[None, :, None], axis=1)
        a_theta = np.zeros_like(bz)
        a_theta[:, 1:] = flux[:, 1:] / r[None, 1:, None]
        radial = -slope[lo:hi][edge, None, None] * a_theta
        angles = np.asarray(azimuths_rad, dtype=float)
        out[edge, :, :, 0] += radial * np.cos(angles)
        out[edge, :, :, 1] += radial * np.sin(angles)
    return lo, hi, out


def hard_edge_settings(config):
    """Validated FEM ``[hard_edge]`` settings, or ``None`` when the method is disabled."""
    if not config or not config.get("enabled", False):
        return None
    residual = float(config["residual_fraction"])
    smoothing = float(config.get("edge_smoothing_mm", 0.0))
    planes = [float(z) for z in config.get("shield_planes_from_tip_mm", ())]
    decay_length_mm(1.0, residual)
    if smoothing < 0 or not all(map(math.isfinite, planes)):
        raise ValueError("Hard-edge smoothing and shield planes must be finite, smoothing non-negative")
    return dict(residual_fraction=residual, edge_smoothing_mm=smoothing, shield_planes_from_tip_mm=planes)
