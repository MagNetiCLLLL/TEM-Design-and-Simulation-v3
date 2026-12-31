"""Trace independent angular scrambles through a verified Nanoprobe FEM field.

Run with PYTHONPATH=src. The optional relay trial changes only the in-memory
column table. The study never modifies working points or replaces archival traces.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c

from temsim.fem.profiles import (default_fem_profile, gun_inputs, input_file, load_profile,
                              paired_tip_population, validate_active_fem_profile, validate_gun_handoff)
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.physics.fei_tip_transport import REST_EV, transport
from temsim.physics.fem_column_geometry import column_grid, column_stops
from temsim.physics.fem_source_sampling import (
    BAND_EDGES, INWARD_PER_NM, angular_quadrature, budget_summary, landing_metrics,
)
from temsim.physics.joint_fem_column import POLAR_INTERPOLATION, propagate


def prepare_launches(profile, budgets, repeats, seed, trial=None, *, original_population=False, gun_trace=None,
                     cold_feg=False, mg_feg=False, stop_session=None):
    """Resolve verified fields and build the tracked grid for either source quadrature."""
    from temsim.gun_module_length import installed_gun_exit_mm

    validate_active_fem_profile(profile)
    exit_m = .001*validate_gun_handoff(profile, editor_exit_mm=installed_gun_exit_mm())
    electric_sha = profile["electrode_request_sha256"]
    request = load_profile(input_file(profile, "electrodes"))["request"]
    source = load_profile(input_file(profile, "source_profile"))
    if (source["electric_request_sha256"] != electric_sha
            or source["source_file_sha256"] != profile["assets"]["original_source"]["sha256"]):
        raise ValueError("The gun stops, source archive and electric field do not match")
    cap = request["cathode_geometry"]
    if cap["apex_radius_nm"] != 100. or cap["cone_half_angle_deg"] != 5.:
        raise ValueError("The solved cathode does not match the FEI transport surface")
    with np.load(input_file(profile, "original_source")) as archive:
        phase, current, digest = paired_tip_population(
            archive["phase"], archive["weight_uA"], sampling=source.get("source_sampling"))
        reference = archive["z"]
    if (digest != profile["source_phase_current_sha256"] or len(current) != profile["source_count"]
            or not np.isclose(current.sum(), profile["source_current_uA"], atol=0, rtol=1e-12)):
        raise ValueError("The paired phase space or total emitted current changed")
    table = load_bore_table(profile, "column")
    if trial is not None:
        from temsim.fem.relay import trial_table
        table = trial_table(profile, table, trial)
    if cold_feg or mg_feg:
        if original_population or repeats != 1 or (cold_feg and mg_feg):
            raise ValueError("Specify a single cold FEG emission budget")
    elif original_population:
        if list(budgets) != [len(phase)] or repeats != 1:
            raise ValueError("The paired archive must be transported once in full")
        launches, weights, parents, bands = phase, current, np.arange(len(current)) // 2, None
        rows = [dict(emitted=len(current))]
    else:
        samples, rows = [], []
        for n in budgets:
            for _ in range(repeats):
                scramble = seed + len(rows)
                samples.append(angular_quadrature(phase, current, cap["apex_radius_nm"], n, scramble))
                rows.append(dict(emitted=n, seed=scramble))
        launches, weights, parents, bands = map(np.concatenate, zip(*samples))
    with np.load(input_file(profile, "electric_fem")) as electric:
        if str(electric["sha"]) != electric_sha:
            raise ValueError("Electrostatic solution mismatch")
        if mg_feg:
            from temsim.physics import mg_emission
            electric = mg_emission.gun_field(profile, electric)
        ef, bf, stops = gun_inputs(source, electric, load_bore_table(profile, "gun"))
        if mg_feg:
            launches, weights, parents, _ = mg_emission.draw(ef, cap, sum(budgets), seed)
            rows, bands = mg_emission.sampling(sum(budgets), seed)["runs"], None
        if cold_feg:
            from temsim.physics.cold_feg_sampling import draw, sampling
            launches, weights, parents, _ = draw(phase, current, ef, sum(budgets), seed)
            rows, bands = sampling(sum(budgets), seed)["runs"], None
        print(f"Tracing {len(launches)} launches from the tip", flush=True)
        if gun_trace is None:
            event, exits, _ = transport(launches, ef, bf, stops, np.empty(0), 0, .5, gun_exit_m=exit_m)
            gun_report = None
        else:
            event, exits, gun_report = gun_trace(launches, weights, ef, bf, stops, exit_m)
        if np.any(event < -2):
            raise ValueError("Unresolved gun trajectories")
        entering = np.flatnonzero(event == -1)
        print(f"{len(entering)} reached the gun exit", flush=True)
        grid = column_grid(reference, exit_m, magnetic_z_m=table["z_m"])
        if abs(grid[-1]*1000 - profile["specimen_upper_surface_z_mm"]) > 1e-7:
            raise ValueError("The field grid does not end at the specimen")
        if stop_session is None:
            radius, _, _ = column_stops(grid, request)
        else:
            if __package__:
                from .stop_session import installed_radii
            else:
                from stop_session import installed_radii
            radius = installed_radii(grid, request, stop_session, column_stops)
        nodes = np.empty(2*len(grid)-1)
        nodes[::2], nodes[1::2] = grid, .5*(grid[1:]+grid[:-1])
        ez = electric["z"]
        j = np.searchsorted(ez, nodes, side="right") - 1
        dz = ez[j+1] - ez[j]
        mesh = dict(z=grid, radius=radius, observations=np.array([0, len(grid)-1]),
                    electric_r=electric["r"], electric_z=ez, electric_v=electric["voltage"],
                    electric_index=j, electric_dz=dz, electric_fraction=(nodes-ez[j])/dz,
                    reference_factor=c/(2*np.sqrt(300000.*(300000.+2*REST_EV))))
        if gun_report is not None:
            mesh["gun_crossovers"] = gun_report
    return mesh, table, exits[entering], entering, rows, weights, parents, bands


def study(profile, budgets, repeats, seed, trial=None):
    if len(set(budgets)) < 2 or repeats < 2 or len(set(budgets)) != len(budgets):
        raise ValueError("Use at least two different budgets and two independent scrambles")
    mesh, table, exits, entering, rows, weights, parents, bands = prepare_launches(
        profile, budgets, repeats, seed, trial)
    end, loss, _, _ = propagate(mesh, table, exits)
    start = 0
    for row in rows:
        stop = start + row["emitted"]
        hit = (entering >= start) & (entering < stop) & (loss == -1)
        ids = entering[hit]
        row.update(landing_metrics(end[hit], weights[ids], parents[ids]))
        row.update(emitted_uA=float(weights[start:stop].sum()),
                   gun_exit=int(np.count_nonzero((entering >= start) & (entering < stop))),
                   landed_by_band=np.bincount(bands[ids], minlength=4).tolist())
        print(json.dumps(row), flush=True)
        start = stop
    return dict(schema="fem-angular-sampling-study-v1",
                method="Independent scrambled Sobol quadrature of uniform emission-site and local tangent "
                       "azimuths conditional on the paired archive's joint radius and energy distribution.",
                limits="Angular refinement only. Effective counts are weight diagnostics, not independent "
                       "sample counts. Radial, energy, field and coherent-wave convergence are untested.",
                metrics="Current-weighted about the landing centroid. D95 is a diameter. Alpha95 uses "
                        "atan of the magnitude of the slope relative to the mean slope. linear_focus "
                        "projects these same rays along their surface tangents (positive downstream). "
                        "These are separate RMS and D95 estimates, not field-traced focal planes.",
                column_interpolation=POLAR_INTERPOLATION,
                source_sha256=profile["source_phase_current_sha256"], field_sha256=str(table["field_sha"]),
                base_solution_sha256=profile["solution_sha256"], relay_trial=trial,
                electrode_request_sha256=profile["electrode_request_sha256"], specimen_mm=float(mesh["z"][-1]*1000),
                proposal_inward_mc_per_nm=INWARD_PER_NM, band_edges_mc=BAND_EDGES, runs=rows,
                comparison=budget_summary(rows))


def main():
    from temsim.fem.resources import limit_worker

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path)
    parser.add_argument("--relay", type=Path, help="Evaluate a separate linear superposition trial")
    parser.add_argument("--budgets", type=int, nargs="+", default=[1024, 4096])
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    report = study(load_profile(args.profile or default_fem_profile()), args.budgets, args.repeats,
                   args.seed, load_profile(args.relay) if args.relay else None)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
