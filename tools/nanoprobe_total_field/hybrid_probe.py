"""Calibrate or replay a separate energy-filtered C2 phase-plate design.

Use a new output directory. No active instrument or stored field is changed.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from temsim.fem.diffraction import calculate_probe
from temsim.fem.probe_screen import screen
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.pupil_corrector import PlateColumn, slit_mask
from temsim.fem.relay import reference, trial_table
from temsim.fem.resources import limit_worker
from temsim.physics.fem_column_geometry import foil_intervals

if __package__:
    from .population_trace import evaluate_population, prepare_population
else:
    from population_trace import evaluate_population, prepare_population


SCHEMA = "temsim-c2-plate-design-v1"
BAND = [300000.30, 300000.50]


def write_json(path, value):
    with path.open("x", encoding="utf-8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def _foil(profile):
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    return next(row for row in rings if row["key"] == "condenser_aperture_2")


def excitation(profile, relay):
    result = load_profile(input_file(profile, "excitation"))
    if result["static_currents_A"] != profile["current_A"]:
        raise ValueError("Winding receipt differs from working point")
    result["static_currents_A"].update(relay["current_A"])
    return result


def calibrate(profile, relay, mesh, table, exits, ids, weights, seed, band, degree):
    foil = _foil(profile)
    k = foil_intervals(mesh["z"], foil)[-1] + 1
    keep = slit_mask(exits, band)
    solver = PlateColumn(mesh, table, exits[keep], np.array([0, k, len(mesh["z"]) - 1]), foil)
    plate = solver.calibrate(weights[ids[keep]], order=degree)
    return dict(
        schema=SCHEMA,
        reference=reference(profile),
        field_sha256=str(table["field_sha"]),
        relay=relay,
        excitation=excitation(profile, relay),
        plate=plate,
        passband_eV=band,
        calibration=dict(
            seed=seed,
            launches=len(weights),
            rays_at_plate=len(solver.at),
            scrambles=mesh["population"]["runs"],
        ),
        method="Ideal nondispersive energy slit at gun exit and unit-transmission scalar "
        "phase at C2 downstream face. Additional design elements, not installed hardware.",
        basis="sum of phase_rad[k]*(x/R)^i*(y/R)^(n-i), n=1..order, i=0..n",
    )


def validate_design(design, profile, table, mesh):
    if (
        design.get("schema") != SCHEMA
        or design["reference"] != reference(profile)
        or design["field_sha256"] != str(table["field_sha"])
        or excitation(profile, design["relay"]) != design["excitation"]
    ):
        raise ValueError("Design must match the field, source and excitation")
    seeds = {row["seed"] for row in design["calibration"]["scrambles"]}
    if any(row["seed"] in seeds for row in mesh["population"]["runs"]):
        raise ValueError("Validation must use independent angular scrambles")


def measure(profile, design, population, *, variant="both"):
    mesh, table, exits, ids, weights, parents = population
    if variant not in ("both", "slit", "plate", "neither"):
        raise ValueError("Unknown control")
    validate_design(design, profile, table, mesh)
    band = design["passband_eV"] if variant in ("both", "slit") else None
    plate = design["plate"] if variant in ("both", "plate") else None
    selected = slit_mask(exits, band)
    passing_ids = ids[selected]
    rays = {}

    def run(grid, field, beam, obs):
        column = PlateColumn(grid, field, beam, obs, _foil(profile))
        end, loss, paths = column.trace(plate)
        live = loss == -1
        landed_ids = passing_ids[live]
        rays.update(
            end=end[live],
            current_uA=weights[landed_ids],
            energy_eV=column.sample_energy_eV,
            ray_ids=landed_ids,
            parent_ids=parents[landed_ids],
            axial_field_T=column.bz_T,
            c2_xy_m=column.at[live[column.active], :2],
        )
        return end, loss, paths

    result = evaluate_population(
        profile, mesh, table, exits[selected], passing_ids, weights, parents, column_runner=run
    )
    result["energy_slit_exit"] = result["gun_exit"]
    result["energy_slit_exit_nA"] = result["gun_exit_nA"]
    result["gun_exit"] = len(exits)
    result["gun_exit_nA"] = float(1000 * weights[ids].sum())
    result["slit_rejected_nA"] = result["gun_exit_nA"] - result["energy_slit_exit_nA"]
    result["beam_selection"] = dict(
        description=("Ideal 0-loss rectangular energy slit" if band else "Full source bandwidth")
        + (" + ideal scalar C2 phase plate" if plate else " + bare C2 foil"),
        passband_eV=band,
        position_mm=1000 * plate["z_m"] if plate else None,
        phase_order=plate["order"] if plate else None,
    )
    result["screen"] = screen(result)
    result["interpretation"] = (
        "Geometric screen at the original specimen entrance only. Gun crossings "
        "use all gun survivors. The downstream population includes all particles passing the energy slit. "
        "No source reweighting after selection. Effective counts are not independent source counts."
    )
    return result, rays


def reconstruct(rays, *, pixels=1024, pitch_nm=0.004, energy_bins=3, phase_order=6, smoothing_scale=1.0):
    return calculate_probe(
        rays["end"],
        rays["current_uA"],
        rays["energy_eV"],
        ray_ids=rays["ray_ids"],
        axial_field_T=float(rays["axial_field_T"]),
        pixels=pixels,
        pitch_nm=pitch_nm,
        energy_bins=energy_bins,
        phase_order=phase_order,
        smoothing_scale=smoothing_scale,
    )


def snapshot(path, report, design, probe):
    wave = probe.metrics
    metadata = dict(
        schema="temsim-fem-probe-v1",
        case="Nanoprobe Normal / separate optical design",
        reference=design["reference"],
        field_sha256=report["field_sha256"],
        current_A=design["excitation"]["static_currents_A"],
        design=design,
        variant=report["variant"],
        sample_z_mm=report["sample_z_mm"],
        source_sampling=report["source_sampling"],
        beam_selection=report["beam_selection"],
        geometric_probe=report["geometric_probe"],
        wave=wave,
        representative_energy_eV=wave["representative_energy_eV"],
        amplitude_scope="Representative coherent channel before residual translation averaging",
    )
    with path.open("xb") as fp:
        np.savez_compressed(
            fp,
            x_nm=probe.x_nm,
            q_inv_nm=probe.q_inv_nm,
            intensity=probe.intensity,
            far_field=probe.far_field,
            amplitude=probe.representative_amplitude,
            pupil=probe.representative_pupil,
            metadata_json=json.dumps(metadata, allow_nan=False),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument(
        "--calibrate", type=Path, metavar="RELAY", help="Train a static plate on this relay"
    )
    action.add_argument("--design", type=Path, help="Frozen design for independent validation")
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--count", type=int)
    parser.add_argument("--band", type=float, nargs=2, default=None, metavar=("LOW_EV", "HIGH_EV"))
    parser.add_argument("--degree", type=int)
    parser.add_argument("--variant", choices=["both", "slit", "plate", "neither"], default="both")
    parser.add_argument("--gun-cache", type=Path, help="Verified per-population gun exit cache")
    parser.add_argument("--particles-only", action="store_true")
    parser.add_argument("--pixels", type=int, default=1024)
    parser.add_argument("--pitch-nm", type=float, default=0.004)
    parser.add_argument("--bins", type=int, default=3)
    parser.add_argument("--phase-order", type=int, default=6)
    args = parser.parse_args()
    if args.design and (args.degree is not None or args.band is not None):
        parser.error("Use the original plate and energy slit for a frozen design")
    if args.calibrate and args.variant != "both":
        parser.error("The ablation controls are available during validation only")
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    profile = load_profile(args.profile)
    design = load_profile(args.design) if args.design else None
    relay = design["relay"] if design is not None else load_profile(args.calibrate)
    count = args.count if args.count is not None else (16384 if args.calibrate else 100000)
    mesh, base, *rays = prepare_population(
        profile,
        angular=True,
        seed=args.seed,
        count=count,
        gun_cache=args.gun_cache,
        record_gun=bool(args.design),
    )
    table = trial_table(profile, base, relay)
    del base
    if args.calibrate:
        design = calibrate(
            profile,
            relay,
            mesh,
            table,
            *rays[:3],
            args.seed,
            args.band if args.band is not None else BAND,
            args.degree if args.degree is not None else 6,
        )
        args.output.mkdir(parents=True)
        write_json(args.output / "design.json", design)
        print("Training only", design["calibration"])
        return
    result, landing = measure(profile, design, (mesh, table, *rays), variant=args.variant)
    result["variant"] = args.variant
    result["design_sha256"] = sha256(args.design.read_bytes()).hexdigest()
    args.output.mkdir(parents=True)
    with (args.output / "landings.npz").open("xb") as stream:
        np.savez_compressed(stream, **landing)
    result["landings_sha256"] = sha256((args.output / "landings.npz").read_bytes()).hexdigest()
    write_json(args.output / "particles.json", result)
    print("Specimen", result["geometric_probe"], flush=True)
    print(
        "Geometry", result["screen"]["status"], "topology", result["screen"]["topology_status"], flush=True
    )
    if not args.particles_only:
        probe = reconstruct(
            landing,
            pixels=args.pixels,
            pitch_nm=args.pitch_nm,
            energy_bins=args.bins,
            phase_order=args.phase_order,
        )
        snapshot(args.output / "probe.npz", result, design, probe)
        write_json(args.output / "wave.json", probe.metrics)
        print(
            "Wave",
            {
                key: probe.metrics[key]
                for key in ("fwhm_nm", "d50_nm", "d80_nm", "d95_nm", "alpha95_mrad", "warnings")
            },
        )


if __name__ == "__main__":
    main()
