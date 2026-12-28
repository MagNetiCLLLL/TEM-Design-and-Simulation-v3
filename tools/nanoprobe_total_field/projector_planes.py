"""Audit intermediate conjugates and receiver scales for two Normal traces."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.resources import limit_worker


_OFFSET_NM = .1


def trace_pencils(tracer, calibration):
    """Use symmetric object pairs in both lab axes at fixed canonical tilt."""
    h = _OFFSET_NM*1.e-6
    rows = []
    for mrad in (0., 1., 10., 30.):
        u = mrad*.001
        states = np.array([[h, 0., u, 0.], [-h, 0., u, 0.], [0., h, 0., u], [0., -h, 0., u],
                           [0., 0., u, 0.], [0., 0., -u, 0.]])
        out = tracer.trace(states, calibration["energy_ev"], canonical=True, keep=0)
        if not out.hit.all():
            raise ValueError(f"Missing {calibration['detector']} pencil hit at {mrad:g} mrad")
        xy = out.final_mm
        sx, sy, diameter = np.linalg.norm(xy[::2]-xy[1::2], axis=1)
        row = dict(canonical_mrad=mrad, on_axis_angle_mrad=1000.*math.asin(u),
                   object_scale_x=float(sx/(2*h)), object_scale_y=float(sy/(2*h)),
                   axis_ray_radius_mm=float(diameter/2))
        if calibration["mode"] == "imaging":
            row["equivalent_object_radius_nm"] = row["axis_ray_radius_mm"]*1.e6/calibration["target"]
        elif u:
            row["effective_length_mm"] = row["axis_ray_radius_mm"]/u
        rows.append(row)
    return rows


def audit(profile, directory):
    report, _ = trial_trace(directory, profile)
    result = dict(field_sha256=report["field_sha256"], landings_sha256=report["landings_sha256"])
    for mode, detector, target in (("diffraction", "flu_screen", 50.), ("imaging", "camera", 100000.)):
        tracer, receipt = solve_projector(profile, report, mode, detector, target=target)
        cal = receipt["calibration"]
        rows = trace_pencils(tracer, cal)
        geometry = receipt["geometry"]
        receiver = {key: geometry[key] for key in ("active_shape", "outer_mm", "pixels", "pitch_um")}
        if mode == "imaging":
            receiver["object_nm_per_pixel"] = 1000.*receiver["pitch_um"]/rows[0]["object_scale_x"]
            receiver["object_pair_separation_pixels"] = 2*_OFFSET_NM/receiver["object_nm_per_pixel"]
        result[mode] = dict(calibration=cal, validation=receipt["validation"], receiver=receiver,
                            lens_peak_z_mm=receipt["field"]["peak_z_mm"], pencils=rows)
        print(f"{mode} at {detector}   {len(cal['intermediate_planes']['images'])} intermediate images   "
              f"|A| {rows[0]['object_scale_x']:.10g}   r(30 mrad) {rows[-1]['axis_ray_radius_mm']:.8g} mm",
              flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="Audit JSON")
    parser.add_argument("--before", type=Path, required=True, help="Baseline illumination directory")
    parser.add_argument("--after", type=Path, required=True, help="Candidate illumination directory")
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    args = parser.parse_args(argv)
    limit_worker()
    profile = load_profile(args.profile)
    validate_active_fem_profile(profile)
    data = dict(schema="fem-projector-planes-v1", object_half_spacing_nm=_OFFSET_NM,
                scope="Intermediate B=0 images and A=0 diffraction planes use first-order canonical transfer. "
                      "Pencils use nonlinear laboratory transport at design energy with u = P_transverse / p. "
                      "Finite-angle radial displacements are single-ray diagnostics, not a resolution estimate.",
                before=audit(profile, args.before), after=audit(profile, args.after))
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
