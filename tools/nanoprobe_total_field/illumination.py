"""Calibrate and retrace FEM illumination modes on one absolutely weighted emission."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem import normal_default
from temsim.fem.coupled_condenser import coupled_defaults, coordinated_currents
from temsim.fem.illumination import (
    Condenser, LENSES, MODE_REPORT, compose_field, effective_source_mm, read_lenses,
    restrict_aperture, set_lenses, split_defaults,
)
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.ray_paths import representative_indices
from temsim.fem.relay import NORMAL_GEOMETRY, reference, trial_currents
from temsim.fem.resources import limit_worker
from temsim.fem.window_study import WindowStudy
from temsim.paths import bundled_root
from temsim.physics.fem_column_geometry import foil_intervals
if __package__:
    from .gun_exit_cache import GunSession
    from .population_trace import GUN_STEP_SCALE, _column, evaluate_population, prepare_population
else:
    from gun_exit_cache import GunSession
    from population_trace import GUN_STEP_SCALE, _column, evaluate_population, prepare_population


def trace(profile, mesh, table, rays, foil, output, *, share=None):
    """Save a display subset from the scored population, never re-sample it."""
    _, entering, weights, parents = rays
    last = foil_intervals(mesh["z"], foil)[-1]

    def record(mesh, table, exits, observations):
        specimen = {}
        try:
            end, loss, paths = _column(mesh, table, exits, observations, specimen=specimen, share=share)
        finally:
            if share is not None:
                share(done=True)
        groups = np.where(loss == -1, 3, np.where(loss > last, 2, 1))
        selected = np.concatenate([representative_indices(np.flatnonzero(groups == g), 64)
                                   for g in (1, 2, 3)])
        z_mm = mesh["z"][observations]*1000.
        gun = mesh.get("gun_trace")
        upstream = gun.paths(entering, exits, selected, groups) if gun is not None else {}
        np.savez_compressed(output / "paths.npz", z_mm=z_mm,
                            xy_mm=paths[selected]*1000., groups=groups[selected],
                            source_ids=entering[selected], field_sha=table["field_sha"], **upstream)
        ids = entering[loss == -1]
        if mesh.get("capture_large_angle_entrance") or mesh.get("capture_normal_entrance"):
            # Two observations in the field-free drift after the foil and
            # before C3. Use the actual observation spacing, in SI units.
            z = mesh["z"][observations]
            left, right = np.searchsorted(z, [.775, .860])
            if not (.770 < z[left] < z[right] < .875):
                raise ValueError("Cannot resolve the pre-C3 drift for pupil reconstruction")
            xy = paths[loss == -1, left].astype(float)
            slope = (paths[loss == -1, right].astype(float)-xy)/(z[right]-z[left])
            specimen["entrance"] = np.column_stack((xy+(.860-z[left])*slope, slope))
            specimen["entrance_z_m"] = .860
        np.savez_compressed(output / "landings.npz", end=end[loss == -1], ray_ids=ids,
                            parent_ids=parents[ids], current_uA=weights[ids], **specimen)
        return end, loss, paths

    # Resolve a waist close to the Mini reference and one in the OL fringe.
    z = mesh.get("objective_base_z", mesh["z"])
    dense = z[(abs(z - 1.5225) < .004) | (z > z[-1] - .012)]
    if mesh.get("resolve_early_waists"):
        dense = np.r_[dense, z[(abs(z-.547) < .003) | (abs(z-.777) < .003) | (abs(z-1.003) < .004)]]
    if mesh.get("cc_calibration"):
        dense = np.r_[dense, z[(abs(z-.772) < .004)]]
    report = evaluate_population(profile, mesh, table, *rays, column_runner=record,
                                 extra_observations_m=dense)
    if mesh.get("gun_trace") is not None:
        report["paths_sha256"] = hashlib.sha256((output / "paths.npz").read_bytes()).hexdigest()
    if len(entering) and mesh.get("gun_trace") is not None:
        from temsim.fem.gun_beam import beam_metrics
        report["gun_beam"] = beam_metrics(rays[0], weights, entering)
    return report


def _fixed_plan(args):
    """Return the fixed proposal directory and default launch count and seed."""
    if args.outer_large_angle:
        return "large_angle_outer", 524288, 98731
    if args.geometric_large_angle:
        return "large_angle_geometric", 524288, 98731
    if args.coil_large_angle:
        return "large_angle_coil", 524288, 98731
    if args.objective_large_angle:
        return "large_angle_objective", 524288, 98731
    if args.flux_large_angle:
        return "large_angle_flux", 262144, 69847
    if args.cc_large_angle:
        return "large_angle_cc", 131072, 43153
    if args.threefold_large_angle:
        return "large_angle_threefold", 65536, 19271
    if args.higher_order_large_angle:
        return "large_angle_higher_order", 65536, 19271
    if args.fixed_large_angle:
        return "large_angle_corrected/nano_probe_large_angle", 4096, 1249
    return None, 4096, normal_default.SEED


def run(args, *, flat_output=False, cold_feg=False, mg_feg=False, share=None):
    profile = load_profile(args.profile)
    mg_feg = mg_feg or args.mg_feg
    folder, _, _ = _fixed_plan(args)
    if folder:
        if __package__:
            from .large_angle_aperture import validate
        else:
            from large_angle_aperture import validate
        proposal = bundled_root() / "docs/nanoprobe/data" / folder / "proposal.json"
        args.output.mkdir(parents=True, exist_ok=False)
        validate(proposal, args.output / "nano_probe_large_angle", args.gun_cache or args.output / "gun.npz",
                 count=args.count, seed=args.seed, diameter=200., profile=profile)
        return
    # Reject missing settings or an incompatible basis before any expensive gun transport.
    selected = None
    mesh_lock = None
    if args.split_return or args.tem_b or args.tecnai:
        from temsim.fem.illumination_mesh import verify_inputs
        mesh_lock = verify_inputs(profile, gun_step=GUN_STEP_SCALE)
    if mg_feg and (not args.split_return or cold_feg):
        raise ValueError("Use the regulated gun only with its Normal B relay")
    if args.split_return:
        dual_drives = (normal_default.mg_relay(profile)["current_A"] if mg_feg
                       else normal_default.dual_gap_drives(profile))
    elif args.relay:
        selected = normal_default.load_relay(profile, args.relay)
        trial_currents(profile, selected)
    request = load_profile(input_file(profile, "electrodes"))["request"]
    foil, = (r for r in request["rings"] if r["key"] == "condenser_aperture_2")
    if flat_output and len(args.mode) != 1:
        raise ValueError("A flat replay directory requires one illumination mode")
    args.output.mkdir(parents=True, exist_ok=flat_output)
    if flat_output and any(args.output.iterdir()):
        raise ValueError("A fresh destination is required for a full tip replay")
    gun_cache = GunSession(args.gun_cache_dir) if args.gun_cache_dir is not None else args.gun_cache
    mesh, table, *rays = prepare_population(
        profile, angular=True, count=args.count, seed=args.seed, gun_cache=gun_cache, record_gun=True,
        capture_display=not args.propose_only, cold_feg=cold_feg, mg_feg=mg_feg)
    source = effective_source_mm(rays[0])
    if mesh_lock and not args.propose_only:
        from temsim.fem.illumination_mesh import check_transport
        check_transport(mesh["z"], GUN_STEP_SCALE)
    original_stops = mesh["radius"]
    split = None
    if args.split or args.split_return:
        from temsim.fem.split_condenser import SplitCondenser
        split = SplitCondenser(profile, table, pitch_mm=args.pitch_mm, return_plate=True,
                               session=args.gun_cache_dir if args.tem_b or args.split_return else None,
                               keep_study=True)
        study = split.study
    else:
        study = WindowStudy(profile, table)
    nominal = study.currents
    for mode in args.mode:
        dest = args.output if flat_output else args.output / mode
        if not flat_output:
            dest.mkdir()
        settings = nominal.copy()
        spot, aperture, angle = split_defaults(mode) if args.split and not args.manual else (590., None, None)
        if args.coupled:
            aperture = coupled_defaults(mode)[3]
        mesh["radius"] = original_stops.copy()
        diameter = restrict_aperture(mesh, foil, args.aperture_um if args.aperture_um is not None else aperture)
        relay, focus_lens = args.relay, args.focus_lens
        if args.coupled and mode != "micro_probe":
            relay = relay or bundled_root() / "docs/nanoprobe/data/relay_screen_trial.json"
        if args.split and not args.manual and mode != "micro_probe":
            relay = relay or bundled_root() / "docs/nanoprobe/data/relay_screen_trial.json"
            focus_lens = focus_lens or "C3"
        recipe = selected if args.relay else (load_profile(relay) if relay else None)
        if recipe is not None:
            settings.update(trial_currents(profile, recipe))
        model = None
        coupled = None
        correction = None
        round_only = (split is not None or args.coupled) and mode == "micro_probe"
        if args.split_return:
            # Manual trims below start from the complete B operating point.
            settings.update(dual_drives)
            settings.update(args.probe_current)
        elif args.split or args.coupled:
            model = Condenser(study, table, split, source, energy_ev=request["high_tension_v"],
                              foil_mm=500*(foil["start_m"]+foil["stop_m"]), radius_mm=diameter*.0005,
                              surface_mm=profile["specimen_upper_surface_z_mm"])
            model.nominal = read_lenses(settings)
            if args.tem_b:
                # Derive the automatic Microprobe settings at the installed OL.
                # Manual OL changes below must not silently refit the Mini.
                model.nominal["OL"] = read_lenses(normal_default.dual_gap_drives(profile))["OL"]
            if args.coupled:
                design, coupled = coordinated_currents(model, mode, spot_mm=args.spot_mm,
                                                      second_mm=args.second_mm, foil_gain=args.foil_gain)
                from temsim.fem.condenser_feedback import BeamResponse, adjust
                monitor = BeamResponse(study, mesh, rays, round_only=round_only)
                design, coupled = adjust(model, mode, monitor, design, coupled)
                del monitor
                # Intermediate C1/C2 trial currents need not image onto the relay.
                model.relay(design, mode)
            else:
                design = model.propose(mode, spot_mm=args.spot_mm if args.spot_mm is not None else spot,
                                       angle_mrad=args.angle_mrad if args.angle_mrad is not None else angle)
            settings = set_lenses(settings, design)
            if (args.coupled and mode == "nano_probe_large_angle"
                    and args.relay is None and not args.baseline_large_angle):
                from temsim.fem.large_angle import apply_correction
                settings, correction = apply_correction(profile, settings)
            if mode == "micro_probe":
                # The Microprobe design does not run the Nanoprobe aberration correction.
                for key in settings:
                    if "hexapole" in key or key in ("qpolx", "qpoly"):
                        settings[key] = 0.
        # Solve collimation before applying any manual currents. A trim is
        # allowed to change the measured cone without retuning another lens.
        if args.tem_b and args.current:
            condenser_base = read_lenses(settings)
        settings = set_lenses(settings, dict(args.current))
        trial = compose_field(study, settings, split, round_only=round_only)
        focus = None
        if focus_lens:
            if __package__:
                from .focus_control import calibrate_focus
            else:
                from focus_control import calibrate_focus
            # With high angular magnification a small training sample can miss
            # the actual RMS focus by tens of nm. Retain every transmitted ray.
            complete = args.coupled and mode == "nano_probe_large_angle"
            focus = calibrate_focus(study, mesh, trial, rays, settings, lens=focus_lens,
                                    target_nm=args.focus_nm, strata=len(rays[0]) if complete else 128)
            settings = set_lenses(settings, {focus_lens: focus["current_A"]})
            trial = compose_field(study, settings, split, round_only=round_only)
        excitation = read_lenses(settings)
        geometry = normal_default.DUAL_GAP if args.split_return else ("split" if split else "installed")
        plan = dict(schema="fem-illumination-v1", mode=mode, reference=reference(profile),
                    geometry=geometry, seed=args.seed, count=args.count,
                    split=split.summary() if split else None, current_A=settings, lenses_A=excitation,
                    focus_calibration=focus, round_only=round_only, field_sha256=str(trial["field_sha"]),
                    effective_source_mm=source, foil_diameter_um=diameter,
                    pencil=model.predict(excitation) if model else None)
        if mesh_lock is not None:
            plan["mesh_lock"] = mesh_lock
        if mg_feg:
            if settings == dual_drives:
                plan["relay_id"] = normal_default.MG_RELAY
            else:
                plan["trimmed_from"] = normal_default.MG_RELAY
        if coupled is not None:
            plan["coupled"] = coupled
        if args.tem_b:
            plan["tem_b"] = True
            if args.current:
                plan["condenser_base_A"] = condenser_base
                plan["condenser_overrides_A"] = dict(args.current)
        if correction is not None:
            plan["large_angle_correction"] = correction
        print(mode, excitation, plan["pencil"], flush=True)
        (dest / "proposal.json").write_text(json.dumps(plan, indent=2, allow_nan=False), encoding="utf-8")
        if args.propose_only:
            continue
        # Record the unmodified pre-C3 drift for the wave calculation without
        # selecting the experimental Large Angle trajectory integrator.
        mesh["capture_normal_entrance"] = mode == normal_default.MODE and (
            args.split_return or (recipe is not None and recipe.get("normal_geometry") == NORMAL_GEOMETRY))
        # Both B modes use the same polar Taylor branch and installed RK4 grid.
        mesh["batch_fixed_b"] = bool(args.split_return or args.tem_b)
        report = trace(profile, mesh, trial, rays, foil, dest, share=share)
        from temsim.fem.probe_screen import incident_cone, screen
        if mode == "micro_probe":
            with np.load(dest / "landings.npz", allow_pickle=False) as landings:
                report["incident_cone"] = incident_cone(landings["end"], landings["current_uA"])
        report["illumination"] = plan
        report["geometric_screen"] = screen(report, mode)
        print("Illumination measurement", report["geometric_screen"]["status"], flush=True)
        report["landings_sha256"] = hashlib.sha256((dest / "landings.npz").read_bytes()).hexdigest()
        selected = report[MODE_REPORT[mode]]
        print(mode, selected["status"], report["geometric_probe"], flush=True)
        print({k: v["waist_z_mm"] for k, v in selected["intervals"].items()}, flush=True)
        (dest / "result.json").write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")
        if (mode == normal_default.MODE and normal_default.is_reference_profile(args.profile)
                and relay and relay.resolve() == normal_default.relay_path().resolve()
                and not (args.current or args.probe_current or args.split or args.coupled or focus_lens)
                and (not args.split_return or args.pitch_mm == normal_default.DUAL_PITCH_MM)
                and (args.count, args.seed, diameter) ==
                (normal_default.COUNT, normal_default.SEED, normal_default.APERTURE_UM)):
            normal_default.verify(dest, profile, dual_gap=args.split_return, cold_feg=cold_feg, mg_feg=mg_feg)
            print("Normal replay PASS: source IDs, weights, specimen coordinates and field identity", flush=True)
        print(f"Tip {report['emitted']} -> gun {report['gun_exit']} -> C2 {report['C2_transmitted']} "
              f"-> specimen {report['sample']}, {report['sample_nA']*1000:.9f} pA", flush=True)
        if flat_output:
            return report


def excitation(value):
    lens, _, ampere = value.partition("=")
    if lens not in LENSES or not np.isfinite(float(ampere)):
        raise argparse.ArgumentTypeError("Specify a lens and signed current, e.g. C3=-4.3")
    return lens, float(ampere)


def corrector_current(value):
    name, _, ampere = value.partition("=")
    if name not in normal_default.PROBE_TRIMS or not np.isfinite(float(ampere)):
        raise argparse.ArgumentTypeError("Specify a signed Normal B probe winding current")
    return name, float(ampere)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--mode", nargs="+", choices=MODE_REPORT, default=[normal_default.MODE])
    parser.add_argument("--reference", action="store_true",
                        help="Start from the uncorrected installed excitation instead of the default Normal relay")
    parser.add_argument("--tem-b", action="store_true",
                        help="Parallel dual-gap Microprobe with the shared B imaging objective")
    parser.add_argument("--count", type=int)
    parser.add_argument("--seed", type=int)
    cache = parser.add_mutually_exclusive_group()
    cache.add_argument("--gun-cache", type=Path, help="Explicit gun-exit .npz, never replaced")
    cache.add_argument("--gun-cache-dir", type=Path,
                       help="Private B session directory for validated, replaceable gun exits")
    section = parser.add_mutually_exclusive_group()
    section.add_argument("--split-return", action="store_true",
                         help="Normal with dual-gap C1/C2, the central return and B relay and corrector currents")
    section.add_argument("--tecnai", action="store_true",
                         help="Normal with the original single-gap C1/C2 cartridge and its calibrated relay")
    section.add_argument("--split", action="store_true", help="Use the experimental two-gap zoom solver")
    parser.add_argument("--manual", action="store_true", help="Disable automatic split zoom, insert, relay and refocus")
    parser.add_argument("--pitch-mm", type=float)
    parser.add_argument("--aperture-um", type=float, help="C2 insert diameter, bounded by the electrode opening")
    parser.add_argument("--coupled", action="store_true", help="Jointly drive the two installed C1/C2 windings")
    parser.add_argument("--baseline-large-angle", action="store_true",
                        help="Use the original Large Angle relay before multipole correction")
    fixed = parser.add_mutually_exclusive_group()
    fixed.add_argument("--fixed-large-angle", action="store_true",
                       help="Repeat the fitted Large Angle currents with 200 Âµm C1 and 13 Âµm C2 inserts")
    fixed.add_argument("--higher-order-large-angle", action="store_true",
                       help="Replay the higher-order Large Angle fit with 200 Âµm C1 and 13 Âµm C2 inserts")
    fixed.add_argument("--threefold-large-angle", action="store_true",
                       help="Replay the threefold and chromatic fit and reconstruct its specimen wave intensity")
    fixed.add_argument("--cc-large-angle", action="store_true",
                       help="Replay the Cc and sidelobe fit at fixed excitation with a wave reconstruction")
    fixed.add_argument("--flux-large-angle", action="store_true",
                       help="Replay the current-preserving Cc fit at fixed excitation with a wave reconstruction")
    fixed.add_argument("--objective-large-angle", action="store_true",
                       help="Replay the experimental objective field design with a 7-channel wave reconstruction. "
                            "Use objective_wave.py for the finer energy comparison.")
    fixed.add_argument("--coil-large-angle", action="store_true",
                       help="Replay the experimental objective coil FEM with a 7-channel wave reconstruction. "
                            "Use objective_wave.py for the finer energy comparison.")
    fixed.add_argument("--geometric-large-angle", action="store_true",
                       help="Replay the higher-order geometric correction with fixed coils and apertures. "
                            "The 7-channel wave retains energy spread. Cc is a diagnostic only.")
    fixed.add_argument("--outer-large-angle", action="store_true",
                       help="Replay the C83, C90, threefold and outer current correction at fixed excitation "
                            "and aperture sizes. The 7-channel wave retains energy spread. Cc is a diagnostic only.")
    parser.add_argument("--spot-mm", type=float, help="First image from tip, weighted waist in coordinated mode")
    parser.add_argument("--second-mm", type=float, help="Second image for installed Microprobe or Large Angle")
    parser.add_argument("--foil-gain", type=float, help="Normal paraxial radius ratio from table entrance to C2 foil")
    parser.add_argument("--angle-mrad", type=float, help="Split-design geometric edge target")
    parser.add_argument("--focus-lens", choices=("C3", "Mini", "OL"))
    parser.add_argument("--focus-nm", type=float, default=0., help="Tangent RMS offset, positive downstream")
    parser.add_argument("--current", type=excitation, action="append", default=[], metavar="LENS=A")
    parser.add_argument("--relay", type=Path, help="Validated downstream trial for installed geometry")
    parser.add_argument("--mg-feg", action="store_true", help="Use the regulated Cold FEG and its matched B relay")
    parser.add_argument("--probe-current", type=corrector_current, action="append", default=[], metavar="WINDING=A")
    parser.add_argument("--propose-only", action="store_true")
    args = parser.parse_args(argv)
    if args.tem_b:
        if (len(dict(args.current)) != len(args.current)
                or not dict(args.current).keys() <= set(normal_default.B_ILLUMINATION_LENSES)):
            parser.error("Use at most one signed --current for each of C1, C2, C3, Mini and OL with --tem-b")
        if (args.mode != ["micro_probe"] or not normal_default.is_reference_profile(args.profile)
                or args.reference or args.coupled or args.split_return
                or args.tecnai or args.manual or args.relay or args.angle_mrad is not None
                or args.focus_lens or args.spot_mm is not None
                or args.pitch_mm not in (None, normal_default.DUAL_PITCH_MM)
                or args.aperture_um not in (None, normal_default.APERTURE_UM)):
            parser.error("Use --tem-b with --mode micro_probe and the standard B aperture and geometry")
        args.split = True
        args.pitch_mm = normal_default.DUAL_PITCH_MM
        args.aperture_um = normal_default.APERTURE_UM
        if args.count is None:
            args.count = normal_default.COUNT
        if args.seed is None:
            args.seed = normal_default.SEED
    folder, count, seed = _fixed_plan(args)
    if args.seed is None:
        args.seed = seed
    if args.reference and (args.relay or args.split or args.coupled or folder):
        parser.error("--reference is for installed excitation without a relay or automatic design")
    canonical = args.mode == [normal_default.MODE] and normal_default.is_reference_profile(args.profile)
    if args.split_return or args.tecnai:
        if (not canonical or args.reference or args.manual or args.coupled or folder or args.focus_lens
                or (args.relay and args.relay.resolve() != normal_default.relay_path().resolve())):
            parser.error("Select the Normal FEM reference and its fixed relay for --split-return or --tecnai")
    elif canonical and not (args.reference or args.relay or args.split or args.coupled or args.manual
                            or args.current or args.focus_lens or folder):
        args.split_return = True
    if args.split_return or args.tecnai:
        args.relay = normal_default.relay_path()
        if args.aperture_um is None:
            args.aperture_um = normal_default.APERTURE_UM
    if args.gun_cache_dir is not None and not (args.split_return or args.tem_b):
        parser.error("Gun session reuse requires the Normal B or Microprobe B relay")
    if args.mg_feg and not args.split_return:
        parser.error("Use --mg-feg with the dual-gap Normal B relay")
    if args.split_return and len(dict(args.current)) != len(args.current):
        parser.error("Use one signed --current per lens with --split-return")
    if args.probe_current and (not args.split_return or len(dict(args.probe_current)) != len(args.probe_current)):
        parser.error("Use unique --probe-current windings with --split-return")
    if args.pitch_mm is None:
        args.pitch_mm = normal_default.DUAL_PITCH_MM if args.split_return else 1.
    if args.split_return and args.pitch_mm != .5:
        parser.error("Normal B uses the fixed 0.5 mm C1/C2 mesh. Use --split for resolution studies.")
    if (args.split_return or args.split) and not .5 <= args.pitch_mm <= 2.:
        parser.error("Choose a C1/C2 mesh pitch between 0.5 and 2 mm")
    if args.count is None:
        use_normal = (args.mode == [normal_default.MODE] and args.relay is not None
                      and args.relay.resolve() == normal_default.relay_path().resolve())
        args.count = normal_default.COUNT if use_normal else count
    if args.count < 16 or args.count % 16 or args.seed < 0:
        parser.error("Use a positive multiple of 16 launches and a non-negative seed")
    if folder and (
            args.mode != ["nano_probe_large_angle"] or args.split or args.manual
            or args.coupled or args.current or args.relay or args.propose_only or args.focus_lens
            or args.aperture_um is not None or args.baseline_large_angle):
        parser.error("Fixed Large Angle uses saved currents and apertures. Choose only the launch count and seed")
    if args.baseline_large_angle and (not args.coupled or "nano_probe_large_angle" not in args.mode or args.relay):
        parser.error("The Large Angle baseline requires coordinated Large Angle control without a relay override")
    if args.focus_lens and "micro_probe" in args.mode:
        parser.error("Microprobe uses a parallel beam. Probe refocusing is not applicable")
    if args.focus_nm and not args.focus_lens:
        parser.error("--focus-nm requires a --focus-lens")
    if (args.split or args.coupled) and args.relay and "micro_probe" in args.mode:
        parser.error("The Microprobe design does not use Nanoprobe relay settings")
    if args.coupled and (args.split or args.manual or args.current or args.angle_mrad is not None):
        parser.error("Use coordinated targets alone for the original two windings")
    if not args.coupled and (args.second_mm is not None or args.foil_gain is not None):
        parser.error("Second conjugate and foil gain require --coupled")
    if not args.split and not args.coupled and (args.angle_mrad is not None or args.spot_mm is not None):
        parser.error("Choose --coupled or --split for source-image controls")
    return args


def run_normal(output, profile, *, count=normal_default.COUNT, seed=normal_default.SEED, gun_cache=None):
    """Explicit original Normal launch with the shared-gap cartridge."""
    return _run_flat(output, profile, normal_default.options(count, seed), gun_cache)


def run_micro_b(output, profile, *, count=normal_default.COUNT, seed=normal_default.SEED, gun_cache=None):
    """Launch a parallel TEM beam independently from the Normal nanoprobe."""
    options = ["--mode", "micro_probe", "--tem-b", "--count", str(count), "--seed", str(seed)]
    return _run_flat(output, profile, options, gun_cache)


def run_dual_gap(output, profile, *, count=normal_default.COUNT, seed=normal_default.SEED, gun_cache=None,
                 cold_feg=False, mg_feg=False):
    """Run exactly the GUI dual-gap launch, with its four files directly under output."""
    return _run_flat(output, profile, normal_default.dual_gap_options(count, seed), gun_cache,
                     cold_feg=cold_feg, mg_feg=mg_feg)


def _run_flat(output, profile, options, gun_cache, *, cold_feg=False, mg_feg=False):
    argv = [str(output), "--profile", str(profile), *options]
    if gun_cache is not None:
        argv += ["--gun-cache", str(gun_cache)]
    return run(parse_args(argv), flat_output=True, cold_feg=cold_feg, mg_feg=mg_feg)


def main(argv=None):
    args = parse_args(argv)
    if args.gun_cache_dir is None:
        limit_worker()
        return run(args)
    selected, _ = limit_worker(wait_for_capacity=True)
    if __package__:
        from .live_schedule import ColumnShare, background_census, share_display_cores
    else:
        from live_schedule import ColumnShare, background_census, share_display_cores
    if args.current or args.probe_current:
        background_census()
    with share_display_cores(selected) as clock:
        share = ColumnShare(selected, args.gun_cache_dir, clock) if len(selected) > 1 else None
        run(args, share=share)


if __name__ == "__main__":
    main()
