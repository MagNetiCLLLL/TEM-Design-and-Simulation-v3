"""Isolated C3 trial retaining the full magnetic return and winding envelope."""

from math import asin, isfinite, pi, sqrt

from temsim.cad.geometry import SolidSpec, annulus, box, difference
from temsim.cad.section_step import section_volume_mm3


_EVIDENCE = ("https://patents.google.com/patent/US3394254A/en",)
_STATUS = "engineering_reconstruction_not_oem"
_NOTE = ("Trial insulation and split copper heat spreader on the winding OD. "
         "No coolant path, mounting detail, transient or thermal performance is assumed.")


def _strip_area(radius, half_width):
    """Area of the positive-Y half-disk inside |x| <= half_width."""
    return radius**2 * asin(half_width / radius) + half_width * sqrt(radius**2 - half_width**2)


def c3_spreader_trial(rows, *, width_mm=24., setback_mm=.5, slit_mm=1.):
    """Replace the four conflicting passive layers in a separate CAD candidate.

    Both contact areas and volumes sum the two ends. Winding contact refers to
    the continuous electrical insulator. Copper contact excludes the open slit.
    """
    from temsim.cad.fit_trials import _ring, c3_trial

    if any(type(x) not in (int, float) or not isfinite(x) or x <= 0
           for x in (width_mm, setback_mm, slit_mm)):
        raise ValueError("C3 spreader width, setback and slit must be positive finite lengths")
    try:
        before, _, _ = c3_trial(rows)
    except KeyError as exc:
        raise ValueError(f"C3 spreaders require the original end-plate assembly with {exc}") from exc

    prefix = "condenser_lens_3_"
    housing = prefix + "housing"
    pack, = (s for s in before if s.key == prefix + "excitation_coil")
    yoke, = (s for s in before if s.key == prefix + "yoke")
    start, stop, winding_ri, winding_ro = _ring(pack)
    yoke_start, yoke_stop, yoke_ri, _ = _ring(yoke)
    layers = {s.region: s for s in before if s.key == housing and s.region != "body"}
    insulators = [layers[side + "_coil_insulation"] for side in ("upper", "lower")]
    plates = [layers[side + "_cooling_plate"] for side in ("upper", "lower")]
    if len(layers) != 4 or not yoke_start <= start < stop <= yoke_stop:
        raise ValueError("Expected two end stacks on a winding enclosed by the C3 yoke")

    # Reuse the saved passive layer thicknesses radially, leaving the two
    # axial iron faces untouched. The original pack insulation stays in place.
    def thickness(layer):
        a, b, ri, ro = _ring(layer)
        if (ri, ro) != (winding_ri, winding_ro) or not b > a:
            raise ValueError("The original C3 passive layers must span the winding end faces")
        return b - a

    insulation = thickness(insulators[0])
    copper = thickness(plates[0])
    ri = winding_ro + insulation
    ro = ri + copper
    if not winding_ro < ri < ro < yoke_ri:
        raise ValueError("Insufficient radial clearance for the C3 spreaders inside the yoke")
    half_width = slit_mm / 2
    if not 0 < half_width < ri:
        raise ValueError("C3 slit must intersect the copper bore on the positive Y side only")
    a, d = start + setback_mm, stop - setback_mm
    b, c = a + width_mm, d - width_mm
    if not start < a < b < c < d < stop:
        raise ValueError("C3 spreaders require axial clearance at both ends and between bands")
    intervals = [[a, b], [c, d]]
    after = [s for s in before if s.key != housing or s.region == "body"]
    for side, (lo, hi) in zip(("upper", "lower"), intervals):
        # Extend the tool past the copper radius and axial faces. The y=0
        # section still shows the original radii on both sides of the axis.
        cutter = box((0., ro, (lo + hi)/2), (slit_mm, 2*ro, 2*width_mm))
        after.append(SolidSpec(housing, side + "_spreader_insulation", "insulator",
                               annulus(lo, hi, winding_ro, ri), _EVIDENCE, _STATUS, _NOTE))
        after.append(SolidSpec(housing, side + "_spreader", "copper_cooling_plate",
                               difference(annulus(lo, hi, ri, ro), cutter), _EVIDENCE, _STATUS, _NOTE))

    original = sum(section_volume_mm3(s) for s in plates)
    removed = 2*width_mm * (_strip_area(ro, half_width) - _strip_area(ri, half_width))
    revised = 2*width_mm*pi*(ro**2 - ri**2) - removed
    contact_angle = 2*(pi - asin(half_width / ri))
    info = dict(width_mm=width_mm, setback_mm=setback_mm, slit_mm=slit_mm,
                insulation_mm=insulation, copper_mm=copper, yoke_clearance_mm=yoke_ri-ro,
                intervals_mm=intervals, removed_iron_mm3=0., original_copper_mm3=original,
                spreader_copper_mm3=revised, copper_change_percent=100*(revised/original-1),
                original_contact_mm2=2*pi*(winding_ro**2 - winding_ri**2),
                winding_contact_mm2=4*pi*winding_ro*width_mm,
                copper_contact_mm2=2*contact_angle*ri*width_mm, slit_removed_mm3=removed)
    return before, tuple(after), info
