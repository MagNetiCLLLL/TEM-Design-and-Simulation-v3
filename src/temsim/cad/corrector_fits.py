"""Local mechanical sensitivity of the native probe and image hexapoles.

Lengths are in millimetres. Each assembly is screened at its saved azimuth.
See docs/references/corrector-fits.md for the bounds and excluded effects.
"""

from math import asin, atan, atan2, cos, degrees, hypot, isfinite, radians, remainder, sin, sqrt, tan

from temsim.cad.catalog import part_solids
from temsim.cad.column_checks import _tube_od
from temsim.cad.probe_hexapole_support import hexapole_support_dimensions
from temsim.cad.vacuum_tube import CONTINUOUS_TUBE_KEY, PROFILE
from temsim.deflector_support_geometry import deflector_support_dimensions
from temsim.multipole_winding import multipole_winding_envelopes
from temsim.transverse_winding import transverse_winding_envelopes


# Relative translation, size error per face, tilt (mrad), relative clocking (deg).
# Illustrative deterministic perturbations, without assumed probability or yield.
SCENARIOS = (("small", .015, .005, 1., .05), ("combined", .030, .010, 2., .50))


def _limit(value):
    """A non-positive budget leaves no strict clearance, even at zero error."""
    return round(value, 10) if value > 0 else None


def _tilt_limit(available, lever, radius):
    # D = h tan(t) + R (sec(t) - 1). Solve in tan(t/2) without cancellation.
    if available <= 0:
        return None
    return 2000 * atan(available / (lever + sqrt(lever**2 + available*(available + 2*radius))))


def _clock_margin(bands, angle_deg):
    """Minimum band-edge distance from an opposing rectangular pin side."""
    return min(r*sin(max(0., angle-radians(angle_deg))) - half for r, angle, half in bands)


def _screen(key, peer, check, description, nominal, engagement, lever, radius, *, bands=()):
    if (not all(isfinite(v) for v in (nominal, engagement, lever, radius))
            or min(engagement, lever, radius) <= 0):
        raise ValueError(f"{key} has invalid dimensions for {check}")
    cases = []
    for name, offset, error, tilt, clock in SCENARIOS:
        t = tilt*.001
        # Secant bound also covers the loss of radial projection of a finite opening.
        loss = lever*tan(t) + 2*radius*sin(t/2)**2/cos(t)
        initial = _clock_margin(bands, clock) if bands else nominal
        remaining = initial - offset - 2*error - loss
        row = dict(name=name, offset_mm=offset, radial_error_per_surface_mm=error,
                   tilt_mrad=tilt, clock_error_deg=clock if bands else 0.,
                   tilt_loss_mm=round(loss, 10), margin_mm=round(remaining, 10),
                   offset_limit_mm=_limit(initial - 2*error - loss),
                   tilt_limit_mrad=_tilt_limit(initial-offset-2*error, lever, radius),
                   radial_error_limit_per_surface_mm=_limit((initial-offset-loss)/2))
        if bands:
            row["clock_limit_deg"] = _limit(min(degrees(angle - asin(min(1., (half + offset + 2*error + loss)/r)))
                                                  for r, angle, half in bands))
        cases.append(row)
    remaining = min(case["margin_mm"] for case in cases)
    return dict(key=key, peer_key=peer, check=check, nominal_mm=round(nominal, 10),
                margin_mm=remaining, engagement_mm=round(engagement, 10),
                lever_mm=round(lever, 10), projection_radius_mm=round(radius, 10), scenarios=cases,
                status="error" if nominal < 0 else "review" if remaining <= 0 else "pass",
                detail=f"{description}. Nominal {nominal:.6g} mm, lowest screened margin {remaining:.6g} mm.")


def _probe_fits(hp, insert, geometry):
    d = hexapole_support_dimensions(hp)
    if not d:
        raise ValueError("No native probe former or bedding geometry")
    key = hp["key"]
    length = d["coil_end_radius_mm"] - d["coil_start_radius_mm"] + 2*d["flange_thickness_mm"]
    for axis, size in (("tangential", "width"), ("axial", "height")):
        yield _screen(key, key, "former_bedding_"+axis,
                      f"Minimum {axis} bonding layer around the pin across the radial former",
                      d[f"core_bedding_{axis}_thickness_mm"], length, length/2, d[f"former_inner_{size}_mm"]/2)
    if insert is None:
        return
    support = deflector_support_dimensions(insert)
    if not support:
        raise ValueError("The probe DPH radial laminate is unspecified")
    start, stop = support["material_start_mm"], support["material_end_mm"]
    length = stop-start
    mid = (start+stop)/2
    # A tilted insert can extend axially beyond its nominal faces. Bound the OD
    # over its entire swept sphere, including any tapered sections of the liner.
    reach = hypot(length/2, support["material_outer_radius_mm"])
    profile = geometry[PROFILE]
    if profile[0][0] > mid-reach or profile[-1][0] < mid+reach:
        raise ValueError("Incomplete liner profile over the DPH sweep")
    tube = _tube_od(profile, mid-reach, mid+reach)/2
    bore = d["inner_radius_mm"]
    if not d["start_mm"] <= start < stop <= d["end_mm"]:
        raise ValueError("Supported DPH extends beyond its assigned host")
    # Isolate a geometric sensitivity trial. The laminate recipe also changes
    # the interlayer bond when the carrier and outer cover are thinner.
    trial = None
    if support["carrier_thickness_mm"] == support["cover_thickness_mm"] == .040:
        trial = deflector_support_dimensions(dict(insert, winding_support_carrier_thickness_mm=.035,
                                                  winding_support_cover_thickness_mm=.035))
    for side, boundary, sign, peer, label in (
            ("inner", tube, 1., CONTINUOUS_TUBE_KEY, "DPH carrier to liner"),
            ("outer", bore, -1., key, "DPH outer cover to pole-tip bore")):
        field = "material_"+side+"_radius_mm"
        def evaluate(values):
            radius = values[field]
            return _screen(insert["key"], peer, "dph_"+side, label,
                           sign*(radius-boundary), length, length/2, radius)
        fit = evaluate(support)
        if trial:
            alternative = evaluate(trial)
            fit["support_trial"] = dict(carrier_mm=trial["carrier_thickness_mm"], cover_mm=trial["cover_thickness_mm"],
                                        original_bond_mm=round(support["bond_thickness_mm"], 10),
                                        bond_mm=round(trial["bond_thickness_mm"], 10),
                                        nominal_mm=alternative["nominal_mm"], margin_mm=alternative["margin_mm"])
        yield fit

def _unrotate(shape):
    """Recover the actual CAD pin angle, including its installed winding datum."""
    angle = 0.
    while shape["kind"] == "transform":
        matrix = shape["rotation"]
        if any(shape["offset_mm"]) or abs(matrix[2][2]-1.) > 1.e-9:
            raise ValueError("The fitted CAD part has a non-axial transform")
        angle += atan2(matrix[1][0], matrix[0][0])
        shape = shape["shape"]
    return angle, shape


def _clock_bands(pin_angles, coils, stem):
    """Compare all saddle side bands with all pins, using the nearer band edge."""
    cx, _, _ = stem["center_mm"]
    length, width, _ = stem["size_mm"]
    result = []
    for coil in coils:
        angle = radians(coil["azimuth_deg"])
        inner_angle = coil["window_half_angle_rad"]
        outer_angle = radians(coil["span_deg"]/2)
        ri = coil["inner_radius_mm"]
        for pin in pin_angles:
            delta = abs(remainder(angle-pin, radians(360)))
            nearest = max(0., inner_angle-delta, delta-outer_angle)
            if nearest >= radians(90):
                continue
            if not cx-length/2 < ri*cos(nearest) < cx+length/2:
                continue  # Behind the shoe or beyond the reach of this stem.
            result.append((ri, nearest, width/2))
    if not result:
        raise ValueError("Saddle bands do not project onto the rectangular part of a stem")
    return result


def _image_fits(hp, insert, rows):
    key = hp["key"]
    cad = {s.region: s for s in part_solids(hp, rows)}
    pin_angles = [_unrotate(cad[f"pole_pin_{index}"].shape)[0] for index in range(1, 7)]
    _, pin = _unrotate(cad["pole_pin_1"].shape)
    shoe, cut_stem = pin["shapes"]
    stem = cut_stem["base"]
    _, width, height = stem["size_mm"]
    packs = multipole_winding_envelopes(hp, rows)
    if packs:
        pack = packs[0]
        start, stop = pack["radial_start_mm"], pack["radial_end_mm"]
        opening = pack["window_width_mm"], pack["window_height_mm"]
        sides = pack["outer_width_mm"], pack["outer_height_mm"]
    else:
        # B-COR HP3 is a bulk rectangular coil without a discrete wire recipe.
        _, winding = _unrotate(cad["coil_1"].shape)
        cx = winding["base"]["center_mm"][0]
        depth, *sides = winding["base"]["size_mm"]
        start, stop = cx-depth/2, cx+depth/2
        opening = winding["tools"][0]["size_mm"][1:]
    length = stop-start
    for axis, size, aperture in zip(("tangential", "axial"), (width, height), opening, strict=True):
        yield _screen(key, key, "coil_window_"+axis, f"Pin to {axis} winding window across radial depth",
                      (aperture-size)/2, length, length/2, aperture/2)
    seat = cad["pole_root_sleeve_1"].parameters["seat_start_radius_mm"]
    yield _screen(key, key, "coil_to_root", "Outer coil face to root sleeve along pin",
                  seat-stop, length, hypot(*sides)/2, length/2)
    if insert is None:
        return
    coils = transverse_winding_envelopes(insert)
    if len(coils) != 4 or any(c["family"] != "saddle" for c in coils):
        raise ValueError("Image DPH study requires two opposed saddle pairs")
    ri = min(c["inner_radius_mm"] for c in coils)
    ro = max(c["outer_radius_mm"] for c in coils)
    span = max(c["end_z_mm"] for c in coils) - min(c["start_z_mm"] for c in coils)
    item = insert["key"]
    yield _screen(item, key, "dph_to_shoe", "Inner saddle to pole shoe, radial bound",
                  ri-shoe["outer_mm"], span, span/2, ri)
    yield _screen(item, key, "dph_to_coil", "Outer saddle to main winding, radial bound",
                  start-ro, span, span/2, ro)
    z = stem["center_mm"][2]
    end_gap = min(min(z-c["start_z_mm"], c["end_z_mm"]-z)-c["band_mm"] for c in coils)-height/2
    yield _screen(item, key, "dph_end_turn", "End band to stem along column axis",
                  end_gap, span, ro, span/2)
    bands = _clock_bands(pin_angles, coils, stem)
    yield _screen(item, key, "dph_clocking", "Nearest saddle side band to any of six stems",
                  _clock_margin(bands, 0.), span, span/2, ro, bands=bands)


def assess_corrector(variant, rows, geometry):
    """Return JSON-ready screening records. Controls without their own CAD are excluded."""
    result = []
    for key, hp in rows.items():
        if key not in {"probe_hp1_hexapole", "probe_hp2_hexapole", "image_hp1_hexapole",
                       "image_hp2_hexapole", "image_hp3_hexapole"}:
            continue
        insert = next((row for row in rows.values() if row.get("parent_key") == key
                       and row.get("mechanical_profile") == "deflector_coil_insert"), None)
        try:
            if hp.get("model_3d") or (insert and insert.get("model_3d")):
                raise ValueError("Edited CAD needs independent fit checks")
            if insert is None and key != "image_hp3_hexapole":
                raise ValueError("No assigned DPH insert")
            items = (_probe_fits(hp, insert, geometry) if key.startswith("probe_")
                     else _image_fits(hp, insert, rows))
            result.extend(items)
        except (ValueError, KeyError, TypeError, IndexError) as exc:
            result.append(dict(key=key, peer_key=key, check="native_geometry", status="review",
                               nominal_mm=None, margin_mm=None, engagement_mm=None, lever_mm=None,
                               scenarios=[], detail=f"Native fit not evaluated. {exc}"))
    return [dict(variant=variant, **row) for row in result]
