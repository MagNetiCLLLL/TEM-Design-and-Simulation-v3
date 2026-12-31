"""Calibrate a projector mode and continue the open FEM beam to a physical receiver."""
import argparse
from contextlib import nullcontext
import json
from pathlib import Path

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import project_bundle, save_projection
from temsim.fem.projector_options import add_projector_options, projector_options
from temsim.fem.resources import limit_worker


def illumination_directory(output):
    """Store a fresh Normal trace beside its projection for later comparison."""
    return output.with_name(output.name + "-illumination")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for projection.json and paths.npz")
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--mode", choices=("imaging", "diffraction"), default="diffraction")
    parser.add_argument("--detector", choices=("camera", "haadf", "flu_screen"), default="camera")
    parser.add_argument("--target", type=float, help="Camera length in mm or imaging magnification")
    version = parser.add_mutually_exclusive_group()
    version.add_argument("--baseline", action="store_true", help="Use the original paraxial branch search")
    version.add_argument("--previous", action="store_true", help="Use the untrimmed Normal B four-image relay")
    version.add_argument("--equivalent", action="store_true", help="Use the historical equivalent Cs map")
    version.add_argument("--original-insert", action="store_true", help="Use the initial unshielded doublet")
    version.add_argument('--prior-chromatic', action='store_true', help='Use the prescribed harmonic OL trim')
    version.add_argument("--prior-band", action="store_true", help="Use the earlier field-optimised B relay")
    version.add_argument("--prior-joint", action="store_true", help="Use the first shielded joint calibration")
    parser.add_argument("--projection-family", choices=("standard", "wide"),
                        help="Select the downstream relay independently of the incident illumination")
    parser.add_argument("--held-projection", type=json.loads,
                        help="Validated operating settings to transport a new beam without refitting")
    parser.add_argument("--session-basis", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--live-preview", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--record-receiver", action="store_true",
                        help="Record the calibrated imaging or diffraction transfer at each installed readout")
    add_projector_options(parser)
    beam = parser.add_mutually_exclusive_group()
    beam.add_argument("--tecnai", action="store_true", help="Trace the previous single-gap Normal insert")
    beam.add_argument("--incident", type=Path, help="Reuse specimen arrivals from this illumination or replay. "
                      "The installed profile otherwise traces Normal into <output>-illumination.")
    beam.add_argument("--reference", action="store_true",
                      help="Use the profile's archived arrivals instead of optimized Normal illumination")
    parser.add_argument("--objective-um", type=float, help="Optional objective aperture diameter in micrometres")
    parser.add_argument("--selected-area-um", type=float, help="Optional selected-area aperture diameter in micrometres")
    args = parser.parse_args(argv)
    if args.tecnai and not normal_default.is_reference_profile(args.profile):
        parser.error("--tecnai requires the standard Normal profile")
    optics = projector_options(parser, args)
    if args.live_preview is not None and (args.session_basis is None
                                          or args.incident is None or args.live_preview == args.output
                                          or args.live_preview.exists()):
        parser.error("A live preview needs fresh session storage and a verified incident beam")
    if args.output.exists():
        parser.error("Choose a new output directory")
    sharing = nullcontext()
    if args.session_basis is not None:
        selected, _ = limit_worker(wait_for_capacity=True)
        if __package__:
            from .live_schedule import background_census, share_display_cores
        else:
            from live_schedule import background_census, share_display_cores
        sharing = share_display_cores(selected)
        if args.live_preview is not None and args.held_projection is not None:
            background_census()
    else:
        limit_worker()
    profile = load_profile(args.profile)
    validate_active_fem_profile(profile)
    incident = args.incident
    if incident is None and not args.reference and normal_default.is_reference_profile(args.profile):
        if __package__:
            from .illumination import run_normal, run_dual_gap
        else:
            from illumination import run_normal, run_dual_gap
        incident = illumination_directory(args.output)
        if incident.exists():
            parser.error(f"Choose a new illumination destination or reuse it with --incident {incident}")
        launch = run_normal if args.tecnai else run_dual_gap
        launch(incident, args.profile)
    action = "Holding" if args.held_projection is not None else "Calibrating"
    print(f"{action} {args.mode} for {args.detector} and tracing specimen arrivals...", flush=True)
    from temsim.fem.projector_session import local_basis
    with local_basis(args.session_basis), sharing:
        receipt, arrays = project_bundle(
            profile, incident, args.mode, args.detector, target=args.target,
            projection_family=args.projection_family, held_projection=args.held_projection,
            live_preview=args.live_preview,
            objective_um=args.objective_um, selected_area_um=args.selected_area_um, record_receiver=args.record_receiver,
            baseline=args.baseline, previous=args.previous, equivalent=args.equivalent,
            original_insert=args.original_insert, prior_joint=args.prior_joint, prior_band=args.prior_band,
            prior_chromatic=args.prior_chromatic, **optics)
    save_projection(args.output, receipt, arrays)
    result = receipt["validation"]
    scale = (f"{result['a_norm']:,.6g}x magnification" if args.mode == "imaging"
             else f"{result['b_norm_mm']:.6g} mm camera length")
    print(f"{result['status']}  {scale}  |  {receipt['detector_rays']:,}/{receipt['specimen_rays']:,} hits  |  "
          f"{receipt['blocked']:,} blocked  |  {receipt['missed']:,} missed  |  {receipt['turned']:,} turned  |  "
          f"{receipt['detector_pA']:.6g} pA")


if __name__ == "__main__":
    main()
