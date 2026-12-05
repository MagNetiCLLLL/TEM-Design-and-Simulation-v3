"""Check the probe-corrector conjugate-plane relations in a total-field FEM working point.

Writes a JSON report; the relations are declared in
configs/operating_modes/corrector_conjugacy.toml.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim.joint_fem import current_total_profile, input_file, load_profile
from temsim.physics.corrector_conjugacy import evaluate
from temsim.physics.fem_column_geometry import column_grid
from temsim.physics.fem_principal_rays import FEMPrincipalTracer


def tracer_for(profile):
    if profile.get("format") != "nanoprobe-total-field-v1":
        raise ValueError("Unsupported total-field working point")
    gun_exit_m = float(profile["gun_exit_z_mm"]) * 1e-3
    with np.load(input_file(profile, "original_source")) as source:
        grid = column_grid(np.asarray(source["z"], float), gun_exit_m)
    surface_m = float(profile["specimen_upper_surface_z_mm"]) * 1e-3
    if abs(grid[-1] - surface_m) > 1e-9:
        raise ValueError("The tracking grid does not end at the specimen upper surface")
    energy = float(profile["electrostatic"]["gun_exit_kinetic_energy"]["current_weighted_mean_eV"])
    with np.load(input_file(profile, "column_table")) as column, np.load(input_file(profile, "electric_fem")) as electric:
        return FEMPrincipalTracer({k: column[k] for k in column.files},
                                  {k: electric[k] for k in ("r", "z", "voltage")}, grid, energy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New JSON report; never overwritten")
    parser.add_argument("--profile", type=Path, default=None, help="Total-field working point (default: packaged)")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Output already exists: {args.output}")
    path = args.profile or current_total_profile()
    profile = load_profile(path)
    tracer = tracer_for(profile)
    report = evaluate(tracer, tracer.specimen_mm)
    report.update(working_point=str(path), solution_sha256=profile["solution_sha256"], case=profile["case"])
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    for key, row in report["relations"].items():
        print(key, row["status"], {k: row.get(k) for k in ("plane_offset_mm", "magnification_error", "coma_free_plane_mm")})
    print("overall", report["status"])


if __name__ == "__main__":
    main()
