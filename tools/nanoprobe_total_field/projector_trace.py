"""Calibrate a projector mode and continue the open FEM beam to a physical receiver."""
import argparse
from pathlib import Path

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import project_bundle, save_projection
from temsim.fem.projector_options import add_projector_options, projector_options
from temsim.fem.resources import limit_worker


def incident_directory(manifest, profile, directory, *, use_reference=False):
    """Choose the same incident beam for projection and the combined ray diagram."""
    if use_reference:
        if directory is not None:
            raise ValueError("Select a reference beam or an illumination directory")
        return None
    if directory is None:
        if not normal_default.is_reference_profile(manifest):
            return None
        directory = normal_default.preview_dir()
    if directory.resolve() == normal_default.preview_dir().resolve():
        normal_default.verify(directory, profile)
    return directory


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for projection.json and paths.npz")
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--mode", choices=("imaging", "diffraction"), default="diffraction")
    parser.add_argument("--detector", choices=("camera", "haadf"), default="camera")
    parser.add_argument("--target", type=float, help="Camera length in mm or imaging magnification")
    add_projector_options(parser)
    beam = parser.add_mutually_exclusive_group()
    beam.add_argument("--incident", type=Path, help="Illumination or replay directory with specimen arrivals")
    beam.add_argument("--reference", action="store_true",
                      help="Use the profile's archived arrivals instead of optimized Normal illumination")
    parser.add_argument("--objective-um", type=float, help="Optional objective aperture diameter in micrometres")
    parser.add_argument("--selected-area-um", type=float, help="Optional selected-area aperture diameter in micrometres")
    args = parser.parse_args(argv)
    optics = projector_options(parser, args)
    if args.output.exists():
        parser.error("Choose a new output directory")
    limit_worker()
    profile = load_profile(args.profile)
    validate_active_fem_profile(profile)
    incident = incident_directory(args.profile, profile, args.incident, use_reference=args.reference)
    print(f"Calibrating {args.mode} for {args.detector} and tracing specimen arrivals...", flush=True)
    receipt, arrays = project_bundle(
        profile, incident, args.mode, args.detector, target=args.target,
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
