"""Measure C1 and C2 near-axis transfer to the active FEM C2 foil. Run with PYTHONPATH=src."""

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.resources import limit_worker
from temsim.fem.profiles import (
    default_fem_profile, input_file, load_profile, validate_active_fem_profile, validate_gun_handoff,
)
from temsim.fem.lens_scan_fields import current_scan_field, lens_currents, load_bore_table, retune_table
from temsim.physics.condenser_response import paraxial_response


def diagnose(profile, step_a=.05, *, subdivisions=2):
    """Use the same validated winding tables and optional C2 supplement as a FEM lens scan."""
    validate_active_fem_profile(profile)
    start = .001*validate_gun_handoff(profile)
    electrodes = load_profile(input_file(profile, "electrodes"))
    if (electrodes["request_sha256"] != profile["electrode_request_sha256"]
            or electrodes["file_sha256"] != profile["assets"]["electric_fem"]["sha256"]):
        raise ValueError("C2 foil or electric field does not match the working point")
    request = electrodes["request"]
    foil = next(r for r in request["rings"] if r["key"] == "condenser_aperture_2")
    stop = .5*(foil["start_m"]+foil["stop_m"])
    energy = float(request["high_tension_v"])
    with np.load(input_file(profile, "electric_fem")) as electric:
        ez = electric["z"]
        section = (ez >= start) & (ez <= stop)
        if (str(electric["sha"]) != electrodes["request_sha256"] or not section.any()
                or not ez[0] <= start < stop <= ez[-1]
                or not np.allclose(electric["voltage"][0, section], energy, rtol=1e-10)):
            raise ValueError("The projected C1/C2 model needs a constant on-axis potential")

    table = load_bore_table(profile, "column")
    z = table["z_m"]
    if not z[0] <= start < stop <= z[-1] or np.any(np.diff(z) <= 0):
        raise ValueError("Gun exit and foil must be inside the FEM column grid")
    grid = np.r_[start, z[(z > start+1e-12) & (z < stop-1e-12)], stop]

    def axial(data):
        return np.interp(grid, z, data["polar_field_T"][:, 0, 0, 2])

    baseline = axial(table)
    del table
    lenses = ("condenser_lens_1", "condenser_lens_2")
    currents = lens_currents(profile)
    if not all(name in currents for name in lenses):
        raise ValueError("Independent C1 and C2 responses are required, including a unit field at zero")
    responses, sources = [], []
    for name in lenses:
        scan = current_scan_field(profile, name, currents[name]+1.)
        responses.append(axial(retune_table(profile, scan, "column"))-baseline)
        unit = scan.get("unit_response")
        sources.append(unit["basis_sha256"] if unit else profile["assets"]["winding_basis"]["sha256"])
    if np.any(np.asarray([baseline, *responses])[:, [0, -1]]):
        raise ValueError("Gun exit and C2 foil must be field-free for this diagnostic")
    report = paraxial_response(grid, baseline, responses, energy, step_a=step_a, subdivisions=subdivisions)
    report.update(schema="fem-condenser-response-v1", gun_exit_mm=start*1000, c2_foil_mm=stop*1000,
                  columns=list(lenses), rows=["A", "B/L"], current_A=[currents[k] for k in lenses],
                  solution_sha256=profile["solution_sha256"], basis_sha256=sources,
                  electrode_request_sha256=electrodes["request_sha256"],
                  method="Paraxial round-lens transfer in the Larmor frame at nominal energy. "
                         "The row maps [r,L*dr/dz] at the gun exit to r at the C2 foil. "
                         "L is the distance between these planes. The Jacobian uses complex-step derivatives.",
                  limits="Conditioning depends on the chosen observables and scale. The test pencils "
                         "do not trace the emitter, aperture losses, downstream optics or aberrations. "
                         "The small residual can depend on FEM mesh errors. No acceptance threshold.")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--step-a", type=float, default=.05, help="Symmetric test perturbation in A")
    parser.add_argument("--subdivisions", type=int, default=2, help="Integration steps per field interval")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    report = diagnose(load_profile(args.profile), args.step_a, subdivisions=args.subdivisions)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
    print("Jacobian [A, B/L] per ampere", report["jacobian_per_A"])
    print("Condition number (null for unresolved rank)", report["condition_number"])
    print("C1 compensation for C2", report["compensation"])


if __name__ == "__main__":
    main()
