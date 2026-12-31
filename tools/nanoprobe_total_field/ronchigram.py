"""Measure the incident Nanoprobe, optionally exposing the calibrated diffraction camera."""
from __future__ import annotations

import argparse
import math
from pathlib import Path

from temsim.fem import illumination_mesh, normal_default
from temsim.fem.object_aberrations import measure
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.ronchi_records import acquire, write_json
from temsim.fem.ronchigram import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--illumination", required=True, type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--orders-only", action="store_true", help="No specimen, projector or camera")
    parser.add_argument("--axial-controls", action="store_true", help="Run independent monoenergetic pencils for the installed Normal B relay")
    parser.add_argument("--camera-cache", type=Path)
    parser.add_argument("--bins", type=int, default=7)
    parser.add_argument("--nodes", type=int, default=12)
    parser.add_argument("--pixels", type=int, default=1024)
    parser.add_argument("--pitch-nm", type=float, default=.009)
    parser.add_argument("--thickness-nm", type=float, default=4.)
    parser.add_argument("--film-seed", type=int, default=731)
    parser.add_argument("--seed", type=int, default=41471)
    parser.add_argument("--exposure-ms", type=float, default=1000.)
    parser.add_argument("--defocus-nm", type=float, default=0.)
    parser.add_argument("--astig-nm", type=float, default=0.)
    parser.add_argument("--azimuth-deg", type=float, default=0.)
    parser.add_argument("--controls", action="store_true", help="Also apply +/-60 nm C10 and +35 nm C12 at 30 deg")
    args = parser.parse_args()
    if not args.orders_only and (
            not 4 <= args.nodes <= 64 or args.bins < 1 or args.pixels < 64 or args.pixels % 2
            or min(args.seed, args.film_seed) < 0
            or not all(math.isfinite(v) and v > 0 for v in (args.pitch_nm, args.exposure_ms, args.thickness_nm))
            or not all(map(math.isfinite, (args.defocus_nm, args.astig_nm, args.azimuth_deg)))):
        parser.error("Check dose, film, seeds, wave grid, aberrations and source sampling (4 to 64 nodes)")
    limit_worker()
    profile = load_profile(args.profile)
    validate_active_fem_profile(profile)
    report, rays = trial_trace(args.illumination, profile)
    plan = report["illumination"]
    if plan.get("mode") not in ("nano_probe", "nano_probe_large_angle"):
        parser.error("Select a Nanoprobe illumination trial")
    if plan.get("geometry") == normal_default.DUAL_GAP:
        normal_default.check_dual_gap(plan)
        if plan.get("mesh_lock") != illumination_mesh.verify_inputs(profile):
            parser.error("The trial and installed column meshes differ")
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    print("Measuring object-plane aberrations from current arrivals", flush=True)
    identity = dict(landings_sha256=report["landings_sha256"], field_sha256=report["field_sha256"],
                    illumination=plan["mode"])
    if args.axial_controls:
        if not normal_default.is_reference_profile(args.profile) or not normal_default.matches_relay(report, profile):
            parser.error("Axial references require the installed Normal B source and matching relay")
        if not __package__:
            import sys
            sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
        from tools.nanoprobe_total_field.object_aberrations import verified, controls, save
        study, inputs = verified(args.illumination)
        if any(study[key] != report[key] for key in ("landings_sha256", "field_sha256")):
            raise ValueError("Specimen arrivals changed before the axial comparison")
        print("Tracing monoenergetic axial pencils from the tip and the gun exit", flush=True)
        study.update(controls(*inputs))
        save(out/"pencils.json", study)
        orders = study["population"]
    else:
        orders = measure(rays)
    write_json(out/"aberrations.json", dict(orders, **identity))
    if args.orders_only:
        return
    from temsim.fem.ronchi_camera import calibrate

    print("Checking the 300 mm diffraction camera transfer", flush=True)
    camera = calibrate(profile, report, cache=args.camera_cache)
    settings = [dict(defocus_nm=args.defocus_nm, astig_nm=args.astig_nm, phi_deg=args.azimuth_deg)]
    if args.controls:
        for f, a, phi in ((-60., 0., 0.), (60., 0., 0.), (0., 35., 30.)):
            setting = dict(defocus_nm=f, astig_nm=a, phi_deg=phi)
            if setting not in settings:
                settings.append(setting)
    wave = prepare(out, rays, settings=settings, pixels=args.pixels, pitch_nm=args.pitch_nm,
                   bins=args.bins, nodes=args.nodes, thickness_nm=args.thickness_nm, seed=args.film_seed)
    wave.update(**identity, mesh=plan["mesh_lock"])
    write_json(out/"wave.json", wave)
    acquire(out, wave, report, camera, exposure_ms=args.exposure_ms, seed=args.seed)


if __name__ == "__main__":
    main()
