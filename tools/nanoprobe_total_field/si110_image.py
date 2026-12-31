"""FEM launch, Si [110] multislice and electron counting at the HAADF plane."""
import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.relay import reference, trial_table
from temsim.fem.resources import limit_worker
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.projector_options import add_projector_options, plot_suffix, projector_options
from temsim.fem.detector_counts import audit_channels, scan_detector
from temsim.fem.si110_scattering import exit_modes
from temsim.fem.illumination import restrict_aperture
from temsim.paths import BUNDLED_SI_CIF, bundled_root
if __package__:
    from . import hybrid_probe as hybrid
    from .abtem_probe_check import _si110
else:
    import hybrid_probe as hybrid
    from abtem_probe_check import _si110


def trace(args, profile):
    mesh, base, exits, ids, weights, parents = hybrid.prepare_population(
        profile, angular=True, count=args.count, seed=args.seed, gun_cache=args.gun_cache, record_gun=True)
    if args.aperture_um is not None:
        restrict_aperture(mesh, hybrid._foil(profile), args.aperture_um)
    if args.variant == "installed":
        rays = {}

        def run(grid, field, beam, obs):
            column = hybrid.PlateColumn(grid, field, beam, obs, hybrid._foil(profile))
            end, loss, paths = column.trace(None)
            landed = ids[loss == -1]
            rays.update(end=end[loss == -1], current_uA=weights[landed], energy_eV=column.sample_energy_eV,
                        ray_ids=landed, parent_ids=parents[landed], axial_field_T=column.bz_T)
            return end, loss, paths

        report = hybrid.evaluate_population(profile, mesh, base, exits, ids, weights, parents, column_runner=run)
        report.update(beam_selection=dict(description="Installed FEM column"), current_A=profile["current_A"])
    else:
        design_path = args.profile.with_name("plate-design.json")
        design = load_profile(design_path)
        field = trial_table(profile, base, design["relay"])
        report, rays = hybrid.measure(profile, design, (mesh, field, exits, ids, weights, parents),
                                      variant=args.variant)
        report.update(current_A=design["excitation"]["static_currents_A"],
                      design_sha256=hashlib.sha256(design_path.read_bytes()).hexdigest())
    if args.aperture_um is not None:
        report["beam_selection"].update(
            description=f"Full bandwidth · {args.aperture_um:g} µm C2 insert · no phase plate",
            insert_um=args.aperture_um)
    report["variant"] = args.variant
    return report, rays


def plot(out, axis, arrays, meta):
    from matplotlib.figure import Figure
    fig = Figure(figsize=(10, 5), layout="constrained")
    a, b = fig.subplots(1, 2)
    ext = float(axis[-1]+(axis[1]-axis[0])/2)*1000.
    image = arrays["detected"]
    panel = a.imshow(image, extent=(-ext,ext,-ext,ext), origin="lower",
                     cmap="inferno", interpolation="none", vmin=0)
    fig.colorbar(panel, ax=a, label="Electrons per dwell", shrink=.78)
    a.set(xlabel="[001] (pm)", ylabel="[1,−1,0] (pm)", title="Si [110] · HAADF hits")
    b.plot(axis*1000, image[len(axis)//2], "o-", color="#13766b", markersize=4)
    b.set(xlabel="[001] (pm)", title="Detected electrons on the central line")
    b.set_ylim(bottom=0.)
    b.grid(alpha=.18)
    length = meta["projection"]["calibration"]["camera_length_mm"]
    model = plot_suffix(meta["projection"])
    fig.suptitle(f"{meta['beam_selection']['description']}\n"
                 f"{length:.4g} mm camera length   ·   {meta['dwell_us']:g} µs per dwell   ·   "
                 f"{meta['counts']['detected']:,} hits{model}", fontsize=12)
    fig.savefig(out/"si110.png", dpi=155)


def save_scan(out, axis, arrays, meta, report, tracer):
    if __package__:
        from .plot_detector_hits import plot_hits
    else:
        from plot_detector_hits import plot_hits
    meta.update(beam="[110]", scan_x="[001]", scan_y="[1,-1,0]", column_separation_nm=float(axis[-1]),
                variant=report["variant"], reference=meta["projection"]["reference"],
                beam_selection=report["beam_selection"], emitted=report["emitted"],
                arrivals=report["sample"], field_sha256=report["field_sha256"],
                source_sampling=report["source_sampling"], sample_z_mm=report["sample_z_mm"],
                cif_sha256=hashlib.sha256(BUNDLED_SI_CIF.read_bytes()).hexdigest(),
                landings_sha256=hashlib.sha256((out / "landings.npz").read_bytes()).hexdigest())
    plot(out, axis, arrays, meta)
    plot_hits(out, meta, tracer)
    meta["plot_sha256"] = hashlib.sha256((out/"si110.png").read_bytes()).hexdigest()
    meta["paths_plot_sha256"] = hashlib.sha256((out/"haadf_paths.png").read_bytes()).hexdigest()
    hybrid.write_json(out / "si110.json", meta)
    np.savez_compressed(out / "si110.npz", x_nm=axis, y_nm=axis, **arrays,
                        metadata_json=json.dumps(meta, allow_nan=False))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--seed", type=int)
    parser.add_argument("--count", type=int)
    parser.add_argument("--samples", type=int, default=17)
    parser.add_argument("--pixels", type=int,
                        help=f"Even grid size. Dual-gap defaults to {normal_default.MG_HAADF_PIXELS} for MG or "
                             f"{normal_default.DUAL_GAP_HAADF_PIXELS} otherwise. Other columns use 512.")
    parser.add_argument("--bins", type=int, default=3)
    parser.add_argument("--multislice", choices=("cpu-fp32", "cpu-fp64", "cuda-fp64"),
                        help="Dual-gap scans default to cpu-fp64. Other columns keep cpu-fp32. "
                             "Both FP64 paths check each mode against native CPU abTEM.")
    parser.add_argument("--dwell-us", type=float, default=1000.)
    parser.add_argument("--shot-seed", type=int, default=4721)
    parser.add_argument("--register-peak", action=argparse.BooleanOptionalAction,
                        help="Center the common incident vacuum peak before scattering (default for Normal halo)")
    parser.add_argument("--camera-length-mm", type=float, default=50.)
    add_projector_options(parser)
    parser.add_argument("--objective-um", type=float, help="Optional objective aperture diameter")
    parser.add_argument("--selected-area-um", type=float, help="Optional selected-area aperture diameter")
    parser.add_argument("--gun-cache", type=Path)
    parser.add_argument("--aperture-um", type=float, help="Geometric C2 insert for the bare relay trial")
    parser.add_argument("--trace", type=Path, help="Reuse a matching hybrid_probe output directory")
    parser.add_argument("--archived", action="store_true", help="Use verified run711 arrivals from 100,000 launches")
    parser.add_argument("--illumination", type=Path, help="Use the actual arrivals from a completed illumination trial")
    parser.add_argument("--tecnai", action="store_true", help="Trace the previous single-gap Normal insert")
    parser.add_argument("--variant", choices=["both", "slit", "plate", "neither", "installed"])
    args = parser.parse_args(argv)
    optics = projector_options(parser, args)
    if args.archived and (args.trace or args.illumination or args.variant not in (None, "both")):
        parser.error("The archived population belongs to the augmented design")
    if args.illumination and (args.trace or args.variant or args.aperture_um is not None):
        parser.error("An illumination trial already specifies the fields and aperture")
    sampling = args.count is not None or args.seed is not None or args.gun_cache is not None
    if sampling and (args.illumination or args.trace or args.archived):
        parser.error("Saved arrivals already specify their source sampling")
    normal = (not (args.illumination or args.variant or args.trace or args.archived)
              and normal_default.is_reference_profile(args.profile))
    if args.tecnai and not normal:
        parser.error("--tecnai requires a fresh standard Normal trace")
    if normal:
        args.illumination = args.output / "illumination"
    if args.count is None:
        args.count = normal_default.COUNT if normal else 4096
    args.seed = normal_default.SEED if args.seed is None else args.seed
    args.variant = "illumination" if args.illumination else (args.variant or "both")
    if args.aperture_um is not None and (args.variant != "neither" or args.trace):
        parser.error("A C2 insert requires a fresh --variant neither trace")
    devices = os.getenv("CUDA_VISIBLE_DEVICES")
    limit_worker()
    profile = load_profile(args.profile)
    validate_active_fem_profile(profile)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    if args.illumination:
        if normal:
            if __package__:
                from .illumination import run_normal, run_dual_gap
            else:
                from illumination import run_normal, run_dual_gap
            launch = run_normal if args.tecnai else run_dual_gap
            launch(args.illumination, args.profile, count=args.count, seed=args.seed, gun_cache=args.gun_cache)
        report, rays = trial_trace(args.illumination, profile)
        if report["illumination"]["mode"] not in ("nano_probe", "nano_probe_large_angle"):
            parser.error("The Si [110] DF scan requires Nanoprobe diffraction")
    elif args.trace or args.archived:
        if args.archived:
            data = bundled_root() / "docs/nanoprobe/data"
            report = load_profile(data / "plate_validation.json")["runs"]["run711"]
            path = args.profile.with_name("plate-landings.npz")
            expected = load_profile(data / "plate_sensitivity.json")["landings_sha256"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
                raise ValueError("Archived plate arrivals changed")
        else:
            report = load_profile(args.trace / "particles.json")
            path = args.trace / "landings.npz"
            if report.get("landings_sha256") != hashlib.sha256(path.read_bytes()).hexdigest():
                raise ValueError("Unverified landing archive. Regenerate this trace with its landing digest.")
        with np.load(path, allow_pickle=False) as archive:
            rays = dict(archive)
        if (args.variant != report["variant"] or len(rays["end"]) != report["sample"]
                or any(report[k] != profile[k] for k in ("solution_sha256", "electrode_request_sha256"))
                or report["source_sha256"] != profile["source_phase_current_sha256"]
                or not np.isclose(float(np.sum(rays["current_uA"]))*1000, report["sample_nA"], rtol=1e-10, atol=0)):
            raise ValueError("Ray archive, optical variant and selected reference must match")
        if args.variant != "installed":
            design_hash = hashlib.sha256(args.profile.with_name("plate-design.json").read_bytes()).hexdigest()
            if report["design_sha256"] != design_hash:
                raise ValueError("Phase plate design differs from the particle trace")
            design = load_profile(args.profile.with_name("plate-design.json"))
            if design["field_sha256"] != report["field_sha256"] or design["reference"] != reference(profile):
                raise ValueError("Particle trace and relay excitation disagree")
            report["current_A"] = design["excitation"]["static_currents_A"]
        else:
            if report["field_sha256"] != profile["solution_sha256"]:
                raise ValueError("Installed excitation differs from the particle trace")
            report["current_A"] = profile["current_A"]
    else:
        report, rays = trace(args, profile)
    np.savez_compressed(out / "landings.npz", **rays)
    report["landings_sha256"] = hashlib.sha256((out / "landings.npz").read_bytes()).hexdigest()
    hybrid.write_json(out / "particles.json", report)
    print("Calibrating the post-specimen field at the HAADF plane", flush=True)
    tracer, projection = solve_projector(
        profile, report, "diffraction", "haadf", target=args.camera_length_mm,
        objective_um=args.objective_um, selected_area_um=args.selected_area_um,
        **optics)
    if not np.isclose(tracer.sample_bz_t, float(rays["axial_field_T"]), rtol=1.e-6, atol=1.e-9):
        raise ValueError("The specimen objective field differs across the handoff")
    register = normal_default.matches_relay(report, profile) if args.register_peak is None else args.register_peak
    dual_gap = (report.get("illumination") or {}).get("geometry") == normal_default.DUAL_GAP
    multislice = args.multislice or ("cpu-fp64" if dual_gap else "cpu-fp32")
    if multislice == "cuda-fp64":
        # Only the explicitly selected multislice backend uses a GPU.
        if devices is None:
            os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        else:
            os.environ["CUDA_VISIBLE_DEVICES"] = devices
    pixels = normal_default.haadf_pixels(report, args.pixels)
    modes = exit_modes(rays, _si110, samples=args.samples, bins=args.bins, pixels=pixels,
                       register_peak=register, multislice=multislice)
    axis, arrays, meta = scan_detector(tracer, projection, modes, dwell_us=args.dwell_us,
                                       seed=args.shot_seed, event_folder=out/"channels")
    save_scan(out, axis, arrays, meta, report, tracer)
    audit = audit_channels(out)
    hybrid.write_json(out / "audit.json", audit)
    print("Recount", audit["status"], audit["pixels"], "scan positions")
    print("Electrons", meta["counts"])
    from temsim.fem.si110 import doublet_evidence
    evidence = doublet_evidence(arrays["detected"])
    hybrid.write_json(out / "measurement.json", evidence)
    print("Si [110] doublet from detected counts", evidence)


if __name__ == "__main__":
    main()
