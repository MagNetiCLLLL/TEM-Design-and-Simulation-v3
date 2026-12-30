"""Check that the selected-area foil selects a specimen region in both modes."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np

from temsim.fem.diffraction_zoom import LENGTHS
from temsim.fem.normal_default import matches_tem_b
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.projector_zoom import TARGETS
from temsim.fem.resources import limit_worker
from temsim.fem.sa_mount import KEY, validate_mount
from temsim.fem.sa_plane import validate_sa


def probe(tracer, receipt):
    """Test 16 chief rays on either side of the projected aperture boundary."""
    validate_mount(receipt)
    cal = receipt["calibration"]
    validate_sa(cal, tracer.geometry.planes_mm)
    sa = cal["sa_plane"]
    index, = [i for i, stop in enumerate(tracer.geometry.stops) if stop[3] == KEY]
    radius = tracer.geometry.stops[index][2]
    phi = np.arange(16)*np.pi/8
    xy = np.column_stack((np.cos(phi), np.sin(phi)))*radius/sa["magnification"]
    states = np.zeros((2, 16, 4))
    states[0, :, :2] = .9*xy
    states[1, :, :2] = 1.1*xy
    rays = tracer.trace(states.reshape(-1, 4), cal["energy_ev"], keep=0, check_turns=True)
    # At high magnification the camera tube can be narrower than the selected
    # object. Test transmission through the foil separately from detector hits.
    passed = rays.stop_z_mm[:16] > tracer.geometry.stops[index][1]
    if not (passed.all() and (rays.stop_index[16:] == index).all()
            and not rays.hit[16:].any()):
        raise ValueError("The selected-area stop did not separate the two specimen rings")
    return dict(mode=cal["mode"], detector=cal["detector"], target=cal["target"],
                camera_length_mm=receipt["validation"]["b_norm_mm"] if cal["mode"] == "diffraction" else None,
                aperture_z_mm=sa["aperture_z_mm"], image_z_mm=sa["image_z_mm"],
                pencil_error_nm=sa["pencil_error_mm"]*1.e6, magnification=sa["magnification"],
                foil_um=2000*radius, selected_um=2000*radius/sa["magnification"],
                inner_passed_foil=int(passed.sum()), inner_hits=int(rays.hit[:16].sum()),
                outer_hits=int(rays.hit[16:].sum()),
                outer_foil_stops=int((rays.stop_index[16:] == index).sum()))


def run(profile, report, output):
    cases = [("imaging", "camera", m) for m in TARGETS]
    cases.append(("diffraction", "flu_screen", 50))
    cases.extend(("diffraction", "camera", length)
                 for length in (LENGTHS if matches_tem_b(report, profile) else (50,)))
    rows = []
    for mode, detector, target in cases:
        tracer, receipt = solve_projector(profile, report, mode, detector, target=target, selected_area_um=20.)
        row = probe(tracer, receipt)
        print(row, flush=True)
        rows.append(row)
    with output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incident", type=Path, help="B Microprobe or Nanoprobe Normal illumination directory")
    parser.add_argument("output", type=Path, help="New selected-area check CSV file")
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    incident, _ = trial_trace(args.incident, profile)
    run(profile, incident, args.output)
