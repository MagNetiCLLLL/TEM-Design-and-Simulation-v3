"""Calibrate a projector mode and continue the open FEM beam to a physical receiver."""
import argparse
from pathlib import Path

from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import project_bundle, save_projection
from temsim.fem.projector_options import add_projector_options, projector_options
from temsim.fem.resources import limit_worker


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for projection.json and paths.npz")
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--mode", choices=("imaging", "diffraction"), default="diffraction")
    parser.add_argument("--detector", choices=("camera", "haadf"), default="camera")
    parser.add_argument("--target", type=float, help="Camera length in mm or imaging magnification")
    add_projector_options(parser)
    parser.add_argument("--incident", type=Path, help="Illumination trial or replay directory with specimen arrivals")
    parser.add_argument("--objective-um", type=float, help="Optional objective aperture diameter in micrometres")
    parser.add_argument("--selected-area-um", type=float, help="Optional selected-area aperture diameter in micrometres")
    args = parser.parse_args(argv)
    optics = projector_options(parser, args)
    if args.output.exists():
        parser.error("Choose a new output directory")
    limit_worker()
    profile = load_profile(args.profile)
    validate_active_fem_profile(profile)
    print(f"Calibrating {args.mode} for {args.detector} and tracing specimen arrivals...", flush=True)
    receipt, arrays = project_bundle(
        profile, args.incident, args.mode, args.detector, target=args.target,
        objective_um=args.objective_um, selected_area_um=args.selected_area_um,
        **optics)
    save_projection(args.output, receipt, arrays)
    result = receipt["validation"]
    scale = (f"{result['a_norm']:,.6g}x magnification" if args.mode == "imaging"
             else f"{result['b_norm_mm']:.6g} mm camera length")
    print(f"{result['status']}  {scale}  |  {receipt['detector_rays']:,}/{receipt['specimen_rays']:,} hits  |  "
          f"{receipt['blocked']:,} blocked  |  {receipt['missed']:,} missed  |  {receipt['turned']:,} turned  |  "
          f"{receipt['detector_pA']:.6g} pA")


if __name__ == "__main__":
    main()
