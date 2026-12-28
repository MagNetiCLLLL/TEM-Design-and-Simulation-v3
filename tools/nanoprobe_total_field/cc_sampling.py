"""Split a complete angular net without breaking pairs or bands, or refine its wave energy grid."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.large_angle_wave import reconstruct
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.physics.fem_source_sampling import landing_metrics


def half_indices(ids, count):
    """Use the first and second halves of each 1/2, 1/4, 1/8, 1/8 Sobol band."""
    if count < 32 or count & (count-1) or np.any((ids < 0) | (ids >= count)):
        raise ValueError("Require a complete angular net with valid launch IDs")
    starts = np.array([0, count//2, 3*count//4, 7*count//8, count])
    midpoints = (starts[1:]+starts[:-1])//2
    band = np.searchsorted(starts, ids, side="right")-1
    return (ids >= midpoints[band]).astype(int)


def measure(directory, energy_bins=None):
    trace, rays = trial_trace(directory, load_profile(default_fem_profile()))
    n = trace["emitted"]
    if trace["source_sampling"] != dict(method="angular_quadrature",
                                       runs=[dict(emitted=n, seed=trace["illumination"]["seed"])]):
        raise ValueError("Require one angular scramble")
    identity = dict(field_sha256=trace["field_sha256"], landings_sha256=trace["landings_sha256"])
    if energy_bins:
        rows = []
        for bins in energy_bins:
            wave = reconstruct(rays, energy_bins=bins)[0]
            if not np.isclose(wave["sample_pA"], trace["sample_nA"]*1.e3, rtol=1.e-9, atol=0.):
                raise ValueError("Changing energy bands changed the current at the specimen")
            rows.append({key: wave[key] for key in ("modes", "rays", "d50_nm", "d95_nm", "alpha95_mrad",
                "outside_05_fraction", "outside_05_peak_ratio", "third_harmonic_fraction", "sample_pA",
                "boundary_fraction", "phase_residual_rms_nm", "warnings")})
            print(directory, rows[-1], flush=True)
        return dict(**identity, energy_checks=rows, scope="All arrivals, varying the energy discretization only.")
    which = half_indices(rays["ray_ids"], n)
    rows = []
    for half in (0, 1):
        ids = which == half
        subset = {k: rays[k][ids] for k in ("end", "entrance", "energy_eV", "current_uA", "parent_ids")}
        subset["axial_field_T"] = rays["axial_field_T"]
        geom = landing_metrics(subset["end"], subset["current_uA"], subset["parent_ids"])
        m = reconstruct(subset)[0]
        wave = {key: m[key] for key in ("d50_nm", "d95_nm", "alpha95_mrad", "outside_05_fraction",
                "outside_05_peak_ratio", "third_harmonic_fraction", "sample_pA", "warnings")}
        rows.append(dict(half=half, launches=n//2, geometric=geom, wave=wave))
        print(directory, half, wave, flush=True)
    if not np.isclose(sum(row["wave"]["sample_pA"] for row in rows), trace["sample_nA"]*1.e3,
                      rtol=1.e-9, atol=0.):
        raise ValueError("Partition changed the current at the specimen")
    return dict(**identity, halves=rows,
                scope="Two halves of the same angular scramble. Use as a sampling diagnostic only. "
                      "Absolute current is split between the two subsets.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--energy-bins", nargs="+", type=int, help="Reconstruct the full population by band count")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report file")
    result = measure(args.directory, args.energy_bins)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
