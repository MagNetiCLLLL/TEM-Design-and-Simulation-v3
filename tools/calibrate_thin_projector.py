"""Derive the Thin Lens Normal projector settings from installed mechanical planes.

Coordinates are (x in mm, slope in rad) in a frame rotating with the column.
Round-lens rotations commute with drifts and the scalar focal kicks. The method
uses no gun trace, archived results, stored field strengths or fitted ray data.
Use --toml to generate settings or --check to compare the installed calibration.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import math
import tomllib

from scipy.optimize import brentq


LENSES = ("diffraction_lens", "intermediate_lens", "projector_lens_1", "projector_lens_2")
MAGNIFICATION = 100_000.
CAMERA_LENGTH_MM = 50.


@dataclass(frozen=True)
class Geometry:
    specimen: float
    post: float
    descan: float
    lenses: tuple[float, ...]
    receivers: dict[str, float]

    @property
    def gaps(self):
        # Remove only sub-picometre noise from adding axial layout offsets.
        planes = (self.specimen, self.post, *self.lenses)
        return tuple(round(y-x, 9) for x, y in zip(planes, planes[1:]))


def installed_geometry():
    from temsim.assembly.catalog import AssemblyCatalog
    from temsim.optics.column import default_state

    catalog = AssemblyCatalog()
    selection = catalog.default_selection()
    state = default_state()
    catalog.apply(state, selection)
    parts = {lens.key: lens for lens in state.lenses}
    lenses = tuple(float(parts[key].z_mm) for key in LENSES)
    # The post-field principal plane uses the existing objective aperture
    # datum. No physical aperture position, diameter or insertion is edited.
    post = float(state.objective_aperture.z_mm)
    descan = (state.descan_deflector.upper_z_mm + state.descan_deflector.lower_z_mm) / 2
    receivers = {r.key: round(float(r.z_mm), 9) for r in state.recording_planes}
    geometry = Geometry(float(state.sample.z_mm), post, descan, lenses, receivers)
    if not (selection.column == "C3 + Probe Corrector" and selection.recording == "No Energy Filter"
            and state.beam_voltage_kv == 300. and min(geometry.gaps) > 0
            and post < descan < lenses[0] and min(receivers.values()) > lenses[-1]):
        raise ValueError("This calibration requires the default 300 kV C3 probe-corrected layout")
    return geometry


def advance(rows, power, gap):
    """A focal kick at the current plane, followed by a drift."""
    a, b, c, d = rows
    c, d = c - a*power, d - b*power
    return a + c*gap, b + d*gap, c, d


def objective_focal_length(geometry):
    """Hold the same objective image at the descan midpoint in both modes."""
    s = geometry.gaps[0]
    t = round(geometry.descan - geometry.post, 9)
    return s*t/(s+t)


def imaging(geometry, final_gap):
    """Five real conjugates with the first at the descan pair midpoint.

    A pair of equal angular kicks symmetric about this image cancels at the
    final receiver. Divide the remaining relay gain among the three free
    drift intervals with a common ratio of forward to remaining length.
    """
    s, first, *free = geometry.gaps
    t = round(geometry.descan - geometry.post, 9)
    ratio = (MAGNIFICATION * s/final_gap * (first-t)/t)**(1/3)
    focus = [t, *(gap*ratio/(1+ratio) for gap in free), final_gap]
    objects = [s, *(gap-v for gap, v in zip((first, *free), focus))]
    return [u*v/(u+v) for u, v in zip(objects, focus)]


def diffraction(geometry, final_gap):
    """Fourier relay with A=D=0 and B=-50 mm at the receiver.

    D=0 keeps angular scale constant through the drift over the detector
    stack. Keep the objective at the imaging excitation. For each trial DL, the
    remaining three powers are determined by the desired P2 row, followed
    by its slope. Balance the two shortest relay focal lengths (IL and P1).
    """
    s, first, dl_il, il_p1, p1_p2 = geometry.gaps
    post = objective_focal_length(geometry)
    initial = advance((1., s, 0., 1.), 1/post, first)
    a4, b4 = -final_gap/CAMERA_LENGTH_MM, -CAMERA_LENGTH_MM

    def relay(f_dl):
        # Write x(P2) = alpha*x(IL) + beta*tx(IL, incident).
        a, b, c, d = advance(initial, 1/f_dl, dl_il)
        alpha, beta = a4*d - b4*c, b4*a - a4*b
        k = (beta - p1_p2) / il_p1
        il = (k-alpha)/beta
        p1 = (1-k)/p1_p2
        _, b_in, _, d_in = advance(advance((a, b, c, d), il, il_p1), p1, p1_p2)
        p2 = d_in/b_in
        return 1/il, 1/p1, 1/p2

    def difference(f_dl):
        il, p1, _ = relay(f_dl)
        return il - p1

    # Fit the converging branch before the first singular conjugacy.
    f_dl = brentq(difference, .56*dl_il, .59*dl_il, xtol=1e-13)
    return [post, f_dl, *relay(f_dl)]


def verify(geometry, receiver, focal, imaging_mode):
    """Check real-image roots and the full transfer, without counting endpoints."""
    if not math.isclose(focal[0], objective_focal_length(geometry), rel_tol=1.e-12):
        raise ValueError("The objective excitation must stay fixed across projector settings")
    if any(f <= 0 or not math.isfinite(f) for f in focal):
        raise ValueError("The projector requires positive finite focal lengths")
    planes = [geometry.post, *geometry.lenses, receiver]
    rows = (1., geometry.gaps[0], 0., 1.)
    images = []
    for index, (x, y, f) in enumerate(zip(planes, planes[1:], focal)):
        previous_b = rows[1]
        rows = advance(rows, 1/f, y-x)
        if index < len(focal)-1 and previous_b*rows[1] < 0.:
            images.append(x - previous_b/rows[3])
    a, b, c, d = rows
    if imaging_mode:
        if len(images) != 4 or abs(a+MAGNIFICATION) > 1e-5 or abs(b) > 1e-7:
            raise ValueError(f"Unexpected imaging conjugates {images} or transfer {rows}")
    elif max(abs(a), abs(b+CAMERA_LENGTH_MM), abs(c-1/CAMERA_LENGTH_MM), abs(d)) > 1e-7:
        raise ValueError(f"Unexpected diffraction transfer {rows}")
    return dict(ABCD=rows, intermediate_images_mm=images,
                detector_AB_mm={key: [a+(z-receiver)*c, b+(z-receiver)*d]
                                for key, z in geometry.receivers.items()})


def calibrate(geometry):
    settings, checks = {}, {}
    for mode, solve in (("diffraction", diffraction), ("imaging", imaging)):
        for target in (("stem", "screen", "camera") if mode == "diffraction" else ("screen", "camera")):
            receiver = geometry.receivers["camera" if target == "camera" else "flu_screen"]
            focal = solve(geometry, round(receiver-geometry.lenses[-1], 9))
            key = f"{target}_{mode}"
            settings[key] = dict(post_offset_mm=[geometry.gaps[0]], post_f_mm=focal[:1],
                                 lens_f_mm=focal[1:], receiver_z_mm=receiver)
            checks[key] = verify(geometry, receiver, focal, mode == "imaging")
    return settings, checks


def check_installed(geometry, settings):
    from temsim.paths import OPERATING_MODE_CONFIG_ROOT
    with (OPERATING_MODE_CONFIG_ROOT / "thin_projector.toml").open("rb") as stream:
        actual = tomllib.load(stream)
    if settings.keys() != actual.keys():
        raise ValueError("Installed projector profiles differ from the calibrated set")
    for key, row in settings.items():
        stored = actual[key]
        for field, expected in row.items():
            x = stored[field]
            if not isinstance(expected, list):
                expected, x = [expected], [x]
            if len(x) != len(expected) or any(
                    not math.isclose(u, v, rel_tol=1e-12, abs_tol=1e-12) for u, v in zip(x, expected)):
                raise ValueError(f"{key}.{field} differs from the fresh calibration")
        verify(geometry, stored["receiver_z_mm"], stored["post_f_mm"]+stored["lens_f_mm"],
               key.endswith("_imaging"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--toml", action="store_true", help="print the solved focal lengths as TOML")
    parser.add_argument("--check", action="store_true", help="verify the installed profiles against the fresh solve")
    args = parser.parse_args()
    geometry = installed_geometry()
    settings, checks = calibrate(geometry)
    if args.check:
        check_installed(geometry, settings)
    if args.toml:
        for key, row in settings.items():
            print(f"[{key}]")
            for field, value in row.items():
                print(f"{field} = {json.dumps(value, allow_nan=False)}")
            print()
    else:
        print(json.dumps(dict(settings=settings, checks=checks), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
