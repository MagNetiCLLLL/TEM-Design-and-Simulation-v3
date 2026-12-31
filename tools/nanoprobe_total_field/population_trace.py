"""Track a complete paired tip archive or independent angular nets on verified FEM tables.

All currents stay absolute. Only specimen statistics use the landed population.
Intermediate beam waists use the full live history upstream of each physical stop.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.optics.relative_crossovers import fem_relative_crossover_report, gun_crossover_report
from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fei_tip_transport import transport
from temsim.physics.fem_column_geometry import column_landmarks, foil_intervals
from temsim.physics.joint_fem_column import POLAR_INTERPOLATION, _trace_column, column_inputs

if __package__:
    from .gun_exit_cache import GunSession, cached_gun, read_launch, share_launch
else:
    from gun_exit_cache import GunSession, cached_gun, read_launch, share_launch

GUN_STEP_SCALE = .5


def _budgets(count):
    from temsim.physics.fem_source_sampling import angular_budgets
    return angular_budgets(count)


def prepare_launches(*args, **kwargs):
    # A read-only worker with verified gun exits does not draw a Sobol net.
    if __package__:
        from .sampling_study import prepare_launches as launch
    else:
        from sampling_study import prepare_launches as launch
    return launch(*args, **kwargs)


def _gun(phase, weights, electric, magnetic, stops, exit_m, *, record):
    # Match the original replay's gun observations. Discard paths that end at
    # a gun stop before computing the weighted median crossing at the exit.
    z = (np.unique(np.r_[np.linspace(0, .04, 61), np.linspace(.04, exit_m, 151)])
         if record else np.empty(0))
    events = np.empty(len(phase), dtype=np.int32)
    exits = np.empty((len(phase), 10))
    survivors = []
    for start in range(0, len(phase), 5000):
        block = slice(start, start+5000)
        n = len(phase[block])
        event, end, path = transport(phase[block], electric, magnetic, stops, z, n if record else 0,
                                     GUN_STEP_SCALE, gun_exit_m=exit_m)
        if np.any(event < -2):
            raise ValueError("Unresolved gun trajectories")
        events[block], exits[block] = event, end
        if record:
            survivors.append(path[event == -1])
        print(f"Gun {start+n}/{len(phase)}", flush=True)
    crossing = None
    if record:
        paths = np.concatenate(survivors)
        survivors.clear()
        crossing = gun_crossover_report(z * 1000, paths, weights[events == -1] * 1000, gun_exit_mm=exit_m*1000)
    return events, exits, crossing


def prepare_population(profile, *, angular=False, seed=17, count=100000, gun_cache=None,
                       record_gun=False, capture_display=False, cold_feg=False, mg_feg=False):
    """Launch once from the physical tip. Reuse exits only for downstream-only field changes."""
    share = (isinstance(gun_cache, GunSession) and angular and record_gun
             and not (cold_feg or mg_feg) and type(count) is int and 0 < count <= 100000)
    if share and gun_cache.read_only and not capture_display:
        restored = read_launch(gun_cache, profile, count, seed, GUN_STEP_SCALE)
        if restored is not None:
            return restored
    receipt = {} if share and not gun_cache.read_only else None
    sizes = _budgets(count) if angular else [count]
    display = {}

    def trace(phase, weights, electric, magnetic, stops, exit_m):
        if gun_cache is not None:
            result = cached_gun(gun_cache, profile, _gun, phase, weights, electric, magnetic, stops, exit_m,
                                step=GUN_STEP_SCALE, record=record_gun or not angular, seed=seed if angular else None,
                                receipt=receipt)
        else:
            result = _gun(phase, weights, electric, magnetic, stops, exit_m, record=record_gun or not angular)
        if capture_display:
            from temsim.fem.gun_beam import GunTrace
            display["gun_trace"] = GunTrace(phase, electric, magnetic, stops, exit_m, GUN_STEP_SCALE, result[0])
        return result

    source_options = dict(cold_feg=True) if cold_feg else {}
    if mg_feg:
        source_options["mg_feg"] = True
    stop_options = {"stop_session": gun_cache} if isinstance(gun_cache, GunSession) else {}
    mesh, table, exits, entering, rows, weights, parents, _ = prepare_launches(
        profile, sizes, 1, seed, original_population=not angular, gun_trace=trace, **source_options, **stop_options)
    if angular and not source_options:
        # Each independent net integrates the complete emitted current. Pool
        # with fractions n_i / N, never renormalise at an aperture.
        offset = 0
        for size in sizes:
            weights[offset:offset+size] *= size/count
            offset += size
    if not np.isclose(weights.sum(), profile["source_current_uA"], rtol=1e-12, atol=0):
        raise ValueError("Population current differs from the immutable tip current")
    mesh["population"] = dict(method="angular_quadrature" if angular else "paired_tip_archive", runs=rows)
    if cold_feg:
        from temsim.physics.cold_feg_sampling import sampling
        mesh["population"] = sampling(count, seed)
    if mg_feg:
        from temsim.physics.mg_emission import sampling
        mesh["population"] = sampling(count, seed)
    if receipt:
        share_launch(gun_cache, profile, count, seed, GUN_STEP_SCALE, receipt, mesh, table, weights, parents)
    mesh.update(display)
    return mesh, table, exits, entering, weights, parents


def _column(mesh, table, exits, observations, *, chunk=4096, specimen=None, share=None):
    """Prepare the full RK grid once, then retain only common beam observation planes."""
    # Ten RK output rings cover the usual beam envelope and all four
    # cubic neighbours through eight radial cells. Keep the original full radii,
    # material partitions and native stencils. Expand on any domain loss.
    installed = bool(mesh.get("batch_fixed_b"))
    initial, energies, field, scales, ep, r2, factor, polar = column_inputs(
        mesh, table, exits, output_rings=10 if installed else None)
    inner = inner_coefficients(field) if polar else np.empty((0, 21, 3))
    end = np.empty_like(initial)
    loss = np.empty(len(initial), dtype=np.int64)
    # Store each plane contiguously. The covariance tests visit all particles
    # at one plane at a time and preserve the NaNs after each actual stop.
    paths = np.empty((len(observations), len(initial), 2), dtype=np.float32)
    propagate = _trace_column
    from temsim.physics.mg_emission import METHOD as regulated
    matched = (mesh.get("capture_normal_entrance") and mesh.get("population", {}).get("method") == regulated)
    if mesh.get("capture_large_angle_entrance") or matched or installed:
        from functools import partial
        from temsim.physics.fem_inner_batch import trace_batch
        propagate = partial(trace_batch, vector=bool(installed or matched or mesh.get("objective_rk_substeps")))
    for start in range(0, len(initial), chunk):
        if share is not None:
            share()
        block = slice(start, start+chunk)
        final, losses, history = propagate(
            initial[block], energies[block], mesh["z"], mesh["radius"], observations,
            field, scales, ep, r2, factor, polar, None, inner)
        if installed and polar and field.shape[1] < len(scales) and np.any(losses < -1):
            # A complete block must be scored on the same field. Rebuild
            # once and retain all rings for the remaining particles too.
            initial, energies, field, scales, ep, r2, factor, polar = column_inputs(mesh, table, exits)
            inner = inner_coefficients(field)
            final, losses, history = propagate(
                initial[block], energies[block], mesh["z"], mesh["radius"], observations,
                field, scales, ep, r2, factor, polar, None, inner)
        if (installed or matched) and not start:
            # Check the first vector packets against the scalar RK4 code on
            # this actual field, including aperture events and all observations.
            n = min(256 if matched else 16, len(final))
            check = _trace_column(initial[:n], energies[:n], mesh["z"], mesh["radius"], observations,
                                  field, scales, ep, r2, factor, polar, None, inner)
            if not all(np.array_equal(x[:n], y, equal_nan=True)
                       for x, y in zip((final, losses, history), check, strict=True)):
                raise ValueError("Batched and scalar B trajectories disagree")
            print(f"Verified {n} batched B paths against scalar transport", flush=True)
        if np.any(losses < -1):
            raise ValueError(f"Column ray {start+np.flatnonzero(losses < -1)[0]} left the validated field volume")
        end[block], loss[block] = final, losses
        paths[:, block] = history.swapaxes(0, 1)
        print(f"Column {start+len(final)}/{len(initial)}", flush=True)
    if specimen is not None:
        from temsim.fem.pupil_corrector import potential
        live = loss == -1
        specimen.update(energy_eV=energies[live] + (potential(end[live], ep[-1], r2)
                                                   - potential(initial[live], ep[0], r2)),
                        axial_field_T=float(field[-1, 0, 0, 2]))
    return end, loss, paths.swapaxes(0, 1)


def _metrics(end, loss, last, entering, weights, parents):
    """Aggregate all weighted arrivals once, never average chunk radii or quantiles."""
    from temsim.physics.fem_source_sampling import landing_metrics
    landed = loss == -1
    transmitted = landed | (loss > last)
    ids = entering[landed]
    source = float(weights.sum())
    current = float(weights[ids].sum())
    c2_current = float(weights[entering[transmitted]].sum())
    return dict(emitted=len(weights), emitted_nA=source*1e3,
                gun_exit=len(entering), gun_exit_nA=float(weights[entering].sum()*1e3),
                C2_transmitted=int(transmitted.sum()), C2_transmitted_nA=1e3*c2_current,
                sample=len(ids), sample_nA=1e3*current, transmission_fraction=current/source,
                C2_transmission_fraction=c2_current/source,
                geometric_probe=landing_metrics(end[landed], weights[ids], parents[ids]))


def evaluate_population(profile, mesh, table, exits, entering, weights, parents, *, column_runner=None,
                        extra_observations_m=()):
    """Trace every gun survivor. Compare three interval rules on the same weighted live histories."""
    from temsim.optics.relative_crossovers import CrossoverMoments, fem_microprobe_regions, sampled_relative_crossover_report

    if (weights.ndim != 1 or parents.shape != weights.shape or not np.isfinite(weights).all()
            or np.any(weights <= 0) or entering.shape != (len(exits),)
            or entering.dtype.kind not in "iu" or np.any(entering < 0) or np.any(entering >= len(weights))
            or len(np.unique(entering)) != len(entering)
            or not np.isclose(weights.sum(), profile["source_current_uA"], rtol=1e-12, atol=0)):
        raise ValueError("Provide a single complete, positively weighted population with unique gun-exit IDs")
    z = mesh["z"]
    request = load_profile(input_file(profile, "electrodes"))["request"]
    c2, = (ring for ring in request["rings"] if ring["key"] == "condenser_aperture_2")
    foil = foil_intervals(z, c2)
    c2_mm = 500. * (c2["start_m"] + c2["stop_m"])
    if (abs(z[0] - request["domain"]["gun_exit_m"]) > 1.e-12
            or not np.allclose(exits[:, 2], z[0], rtol=0., atol=1.e-12)
            or abs(1000*z[-1] - profile["specimen_upper_surface_z_mm"]) > 1.e-7):
        raise ValueError("Column grid, gun exit and specimen must match the selected working point")
    reference = dict(geometry=load_profile(input_file(profile, "geometry_recipe")),
                     gun_exit_mm=float(z[0]*1000), surface_mm=float(z[-1]*1000), c2_aperture_mm=c2_mm)
    desired = np.r_[np.arange(z[0], z[-1], .001), column_landmarks(z[0]), extra_observations_m]
    # Extra objective RK nodes must not shift the comparison's waist observations.
    if "objective_base_z" in mesh:
        planes = mesh["objective_base_z"]
        requested = np.searchsorted(planes, desired)
        desired = planes[requested[requested < len(planes)]]
    obs = np.unique(np.r_[0, np.searchsorted(z, desired), foil[0], foil[-1]+1, len(z)-1])
    obs = obs[obs < len(z)]
    end, loss, paths = (column_runner or _column)(mesh, table, exits, obs)
    data = _metrics(end, loss, foil[-1], entering, weights, parents)
    history = (z[obs]*1000., paths, weights[entering]*1e3)
    cache = CrossoverMoments(paths, history[2])
    normal = fem_relative_crossover_report(*history, **reference, cache=cache)
    large = fem_relative_crossover_report(*history, **reference, large_angle=True, cache=cache)
    try:
        regions = fem_microprobe_regions(**reference)
    except (KeyError, ValueError, TypeError, IndexError) as exc:
        micro = dict(status="UNRESOLVED", message=str(exc), intervals={})
    else:
        micro = sampled_relative_crossover_report(*history, regions=regions, cache=cache)
    return dict(data, schema="temsim-population-trace-v1",
                source_sampling=mesh.get("population", dict(method="external_launches")),
                source_sha256=profile["source_phase_current_sha256"],
                solution_sha256=profile["solution_sha256"], field_sha256=str(table["field_sha"]),
                electrode_request_sha256=profile["electrode_request_sha256"],
                column_interpolation=POLAR_INTERPOLATION,
                gun_exit_z_mm=reference["gun_exit_mm"], sample_z_mm=reference["surface_mm"],
                column_grid_nodes=len(z), observation_planes=len(obs),
                maximum_observation_step_mm=float(1000*np.diff(z[obs]).max()),
                gun_crossovers=mesh.get("gun_crossovers"),
                relative_crossovers=normal, large_angle_crossovers=large, microprobe_crossovers=micro,
                interpretation="All modes score the same excitation against their respective waist rules. "
                    "Weighted current fractions use emitted current. The specimen result is geometric. "
                    "Linear focus offsets use tangent projections of the landed particles.")


def apply_column_trial(profile, table, trial):
    """Apply a saved mode-specific study without changing the working point."""
    from temsim.fem.relay import reference
    from temsim.fem.window_study import WindowStudy

    if (not isinstance(trial, dict) or trial.get("schema") != "hard-edge-column-study-v1"
            or trial.get("reference") != reference(profile)
            or trial.get("mode") not in ("nano_probe", "nano_probe_large_angle", "micro_probe")):
        raise ValueError("The trial must identify this FEM source, field, stops and illumination mode")
    study = WindowStudy(profile, table)
    currents = trial.get("current_A")
    if (trial.get("basis") != study.summary()["reference"] or not isinstance(currents, dict)
            or currents.keys() != study.currents.keys()):
        raise ValueError("A column trial requires all supported winding currents and matching basis data")
    return study.compose(currents, residual_fraction=trial["residual_fraction"],
                         smoothing_mm=trial["smoothing_mm"])


def main(argv=None):
    from temsim.fem.probe_screen import screen

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    variants = parser.add_mutually_exclusive_group()
    variants.add_argument("--tecnai", action="store_true", help="Select the previous single-gap Normal insert")
    variants.add_argument("--legacy-reference", action="store_true",
                          help="Use the original excitation and paired archive unless --angular is given")
    variants.add_argument("--relay", type=Path)
    variants.add_argument("--column-trial", type=Path, help="Separate indexed Hard-Edge window and current study")
    parser.add_argument("--angular", action="store_true", help="Use independently scrambled weighted angular nets")
    parser.add_argument("--count", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gun-cache", type=Path, help="Create or verify a gun exit .npz for this launch")
    args = parser.parse_args(argv)
    if args.tecnai and not normal_default.is_reference_profile(args.profile):
        parser.error("--tecnai requires the standard Normal profile")
    if args.output.exists():
        raise FileExistsError(args.output)
    limit_worker()
    profile = load_profile(args.profile)
    trial = normal_default.load_relay(profile, args.relay) if args.relay else None
    column = load_profile(args.column_trial) if args.column_trial else None
    if (not args.legacy_reference and not args.column_trial and normal_default.is_reference_profile(args.profile)
            and (args.relay is None or args.relay.resolve() == normal_default.relay_path().resolve())):
        if __package__:
            from .illumination import run_normal, run_dual_gap
        else:
            from illumination import run_normal, run_dual_gap
        launch = run_normal if args.tecnai or args.relay else run_dual_gap
        trial = normal_default.load_relay(profile, normal_default.relay_path())
        with TemporaryDirectory(prefix="temsim-normal-") as folder:
            data = launch(Path(folder), args.profile,
                              count=normal_default.COUNT if args.count is None else args.count,
                              seed=normal_default.SEED if args.seed is None else args.seed,
                              gun_cache=args.gun_cache)
            # The B relay may override the installed Normal corrector and lens drives.
            if launch is run_dual_gap:
                drives = data["illumination"]["current_A"]
                trial["current_A"] = {key: drives[key] for key in trial["current_A"]}
            # This entry point exports a single statistics file, without the landing archive.
            data.pop("landings_sha256", None)
    else:
        mesh, table, *rays = prepare_population(
            profile, angular=args.angular, count=100000 if args.count is None else args.count,
            seed=17 if args.seed is None else args.seed, gun_cache=args.gun_cache)
        if trial is not None:
            from temsim.fem.relay import trial_table
            table = trial_table(profile, table, trial)
        if column is not None:
            table = apply_column_trial(profile, table, column)
        data = evaluate_population(profile, mesh, table, *rays)
    screens = {mode: screen(data, mode) for mode in ("nano_probe", "nano_probe_large_angle", "micro_probe")}
    payload = json.dumps(dict(data, relay_trial=trial, column_trial=column, screens=screens), allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(payload + "\n")
    print(data["geometric_probe"])
    print("Illumination measurement", screens["nano_probe"]["status"])
    print("Column crossover counts", {k: v["column_status"] for k, v in screens.items()})


if __name__ == "__main__":
    main()
