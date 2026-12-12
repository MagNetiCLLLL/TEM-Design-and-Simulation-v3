"""Check the probe-corrector conjugate-plane relations in a total-field FEM working point.

Writes a JSON report; the relations are declared in
configs/operating_modes/corrector_conjugacy.toml.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.profiles import (
    default_fem_profile, input_file, load_profile, validate_active_fem_profile, validate_gun_handoff,
)
from temsim.physics.corrector_conjugacy import evaluate, source_relay_diagnostic
from temsim.physics.fem_column_geometry import column_grid
from temsim.physics.fem_principal_rays import FEMPrincipalTracer


def tracer_for(profile, trial=None):
    if profile.get("format") != "nanoprobe-total-field-v1":
        raise ValueError("Unsupported total-field working point")
    receipt = validate_active_fem_profile(profile)
    gun_exit_m = validate_gun_handoff(profile) * 1e-3
    if receipt["column_table_sha256"] != profile["assets"]["column_table"]["sha256"]:
        raise ValueError("Magnetic column table does not match the FEM receipt")
    electrodes = load_profile(input_file(profile, "electrodes"))
    if (electrodes["file_sha256"] != profile["assets"]["electric_fem"]["sha256"]
            or electrodes["request_sha256"] != profile["electrode_request_sha256"]):
        raise ValueError("Electric field does not match the FEM electrode request")
    with np.load(input_file(profile, "original_source")) as source:
        reference = np.asarray(source["z"], float)
    surface_m = float(profile["specimen_upper_surface_z_mm"]) * 1e-3
    energy = float(profile["electrostatic"]["gun_exit_kinetic_energy"]["current_weighted_mean_eV"])
    with np.load(input_file(profile, "column_table")) as column, np.load(input_file(profile, "electric_fem")) as electric:
        if (str(column["field_sha"]) != profile["solution_sha256"]
                or str(electric["sha"]) != profile["electrode_request_sha256"]):
            raise ValueError("Principal rays require the working point's magnetic and electric fields")
        grid = column_grid(reference, gun_exit_m, magnetic_z_m=column["z_m"])
        if abs(grid[-1] - surface_m) > 1e-9:
            raise ValueError("The tracking grid does not end at the specimen upper surface")
        from temsim.physics.bore_interpolation import identify_column
        table = identify_column(dict(column), receipt["column_table_sha256"])
        if trial is not None:
            from temsim.fem.relay import trial_table
            table = trial_table(profile, table, trial)
        return FEMPrincipalTracer(table, {k: electric[k] for k in ("r", "z", "voltage")}, grid, energy)


def angle_diagnostic(tracer, report, angles_mrad):
    """Reuse the principal images and vary only the aperture rays for the coma fit."""
    from temsim.physics.corrector_conjugacy import coma_free_planes, load_definitions

    rule = load_definitions()["hp1_to_coma_free"]
    relation = report["relations"]["hp1_to_coma_free"]
    lo, hi = relation["search_interval_mm"]
    rows = []
    for angle in angles_mrad:
        if not np.isfinite(angle) or angle <= 0:
            raise ValueError("Use positive finite probe semi-angles in mrad")
        zeros, _ = coma_free_planes(tracer, lo, hi, angle*.001, rule["tilt_mrad"]*.001)
        matches = [(image["z_mm"], z) for image in relation["images"] for z in zeros]
        pair = min(matches, key=lambda ij: abs(ij[0]-ij[1]), default=None)
        rows.append(dict(probe_semi_angle_mrad=angle, tilt_mrad=rule["tilt_mrad"],
                         coma_free_planes_mm=zeros, image_mm=None if pair is None else pair[0],
                         plane_offset_mm=None if pair is None else pair[0]-pair[1]))
    return rows


def main():
    from temsim.fem.resources import limit_worker
    from temsim.physics.joint_fem_column import POLAR_INTERPOLATION
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON report; never overwritten")
    parser.add_argument("--profile", type=Path, default=None, help="FEM working point (default: active Nanoprobe)")
    parser.add_argument("--relay", type=Path, help="Evaluate a separate linear superposition trial")
    parser.add_argument("--coma-angles", type=float, nargs="+", metavar="MRAD",
                        help="Additional radial coma checks, independent of the configured acceptance test")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    limit_worker()
    path = args.profile or default_fem_profile()
    profile = load_profile(path)
    trial = load_profile(args.relay) if args.relay else None
    tracer = tracer_for(profile, trial)
    report = evaluate(tracer, tracer.specimen_mm)
    report["source_relay"] = source_relay_diagnostic(tracer, tracer.specimen_mm)
    if args.coma_angles:
        report["coma_angle_diagnostic"] = angle_diagnostic(tracer, report, args.coma_angles)
        for row in report["coma_angle_diagnostic"]:
            print("Coma diagnostic (mrad, offset mm)", row["probe_semi_angle_mrad"], row["plane_offset_mm"])
    if trial is not None:
        report.update(relay_trial=trial, transport_field_sha256=tracer.field_sha256)
    report.update(working_point=str(path), solution_sha256=profile["solution_sha256"], case=profile["case"],
                  column_interpolation=POLAR_INTERPOLATION,
                  electrode_request_sha256=profile["electrode_request_sha256"], grid_planes=len(tracer.grid))
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(data + "\n")
    for key, row in report["relations"].items():
        print(key, row["status"], {k: row.get(k) for k in ("plane_offset_mm", "magnification_error", "coma_free_plane_mm")})
        if "image" in row:
            print("  diagnostics", {k: row["image"][k] for k in (
                "line_focus_split_mm", "principal_magnifications", "one_sided_difference_m_per_rad")})
    print("HP relations", report["status"])
    print("TL22/TL21 image offset from virtual DP12 (mm, diagnostic only)",
          report["source_relay"]["plane_offset_mm"])


if __name__ == "__main__":
    main()
