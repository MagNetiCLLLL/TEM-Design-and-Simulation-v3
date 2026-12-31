"""Run a Normal B launch and an EELS exposure through vacuum or Si [110]."""

from __future__ import annotations

import argparse
from pathlib import Path

if __name__ == "__main__" and not __package__:
    # A direct script invocation puts the tool directory on the import path.
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from temsim.fem.resources import limit_worker
from temsim.fem.eels_stable import HIGH_GAIN
from tools.nanoprobe_total_field.eels_column import EMITTED_COUNTS, add_source_flags, source_options


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Murphy-Good vacuum examples (use a fresh destination for each run)\n"
            "  %(prog)s exposure --mg-feg --vacuum --emitted 1179648\n"
            f"  %(prog)s survey --mg-feg --vacuum --emitted 1179648 --dispersion {HIGH_GAIN} "
            "--stable-focus --survey"
        ),
    )
    p.add_argument("output", type=Path)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--column", type=Path, help="Explicit Normal B column with its original specimen setting")
    p.add_argument("--field", type=Path, help="Explicit joint 3D field archive")
    p.add_argument(
        "--experimental-mesh", action="store_true", help="Allow research meshes outside the operating profile"
    )
    p.add_argument("--scale", type=int, choices=(1, 2), default=2, help="Axial mesh refinement")
    p.add_argument("--section-scale", type=float, default=2.0, help="Independent transverse remesh (1 to 3)")
    source.add_argument("--emitted", type=int, choices=EMITTED_COUNTS, default=100000)
    p.add_argument("--source-seed", type=int, help="Gun Sobol scramble for a new trace")
    add_source_flags(p)
    p.add_argument("--survey", action="store_true", help="Run the Murphy-Good vacuum survey at matched high gain")
    medium = p.add_mutually_exclusive_group()
    medium.add_argument("--seed", type=int, help="Si scattering seed for a new trace")
    medium.add_argument("--vacuum", action="store_true", help="Pass the empty object plane unchanged")
    p.add_argument("--mono", action="store_true", help="With --vacuum, fix energy at the empty object plane")
    p.add_argument(
        "--dispersion",
        type=float,
        choices=sorted({65, 240, 480, 1600, 4800, 12000, HIGH_GAIN}),
        default=240.0,
    )
    p.add_argument("--stable-focus", action="store_true", help="Matched Si band or native zero-loss optics")
    p.add_argument(
        "--standard-focus", action="store_true", help="480 µm/eV control at the previous blade inclination"
    )
    p.add_argument("--slit-ev", type=float)
    p.add_argument(
        "--blade-trim-um",
        type=float,
        nargs=2,
        metavar=("LEFT", "RIGHT"),
        help="Signed x offsets of the selected-band blades (±1 µm). Scoring window stays fixed.",
    )
    p.add_argument("--paired", action="store_true", help="Use a fixed two-mesh EELS profile")
    p.add_argument("--full-gap", action="store_true", help="Control with the survey guard withdrawn")
    p.add_argument("--centre-ev", type=float, default=0.0)
    p.add_argument("--step", type=float, choices=(0.25, 0.5, 1.0), default=0.5)
    p.add_argument(
        "--no-sext", action="store_true", help="Reference with third-harmonic winding currents disabled"
    )
    args = p.parse_args()
    if args.source_seed is not None and not 0 <= args.source_seed < 2**31:
        p.error("Expected a non-negative 31-bit source seed")
    if args.mono and not args.vacuum:
        p.error("--mono requires --vacuum")
    if (args.cold_feg or args.mg_feg) and not args.vacuum:
        p.error("Cold FEG sampling requires --vacuum")
    if args.survey and (
        not args.mg_feg or not args.vacuum or args.dispersion != HIGH_GAIN or not args.stable_focus
        or args.mono or args.column is not None or args.slit_ev is not None or args.full_gap
    ):
        p.error(
            f"--survey requires --mg-feg --vacuum --dispersion {HIGH_GAIN} --stable-focus "
            "without --mono, --column, --slit-ev or --full-gap"
        )
    if args.stable_focus and (
        args.experimental_mesh
        or args.no_sext
        or args.paired
        or args.standard_focus
        or args.step != 0.5
        or args.dispersion not in (480, HIGH_GAIN)
        or (args.slit_ev is not None and (args.dispersion, args.centre_ev, args.slit_ev) != (480, 16.7, 3.2))
    ):
        p.error(
            f"--stable-focus requires corrected 480 or {HIGH_GAIN} µm/eV on the operating mesh at 0.5 mm. Selection is 16.7 ± 1.6 eV at 480 only."
        )
    if not args.stable_focus and args.dispersion not in (65, 240, 480, 1600, 4800, 12000):
        p.error(f"{HIGH_GAIN} µm/eV requires --stable-focus")
    if args.column is not None and (args.source_seed is not None or args.seed is not None or args.vacuum):
        p.error("A reused column already fixes the source and specimen setting")
    if args.dispersion == 12000 and (args.experimental_mesh or args.no_sext or args.step != 0.5):
        p.error("12000 µm/eV requires the installed corrected optics, fixed mesh and 0.5 mm tracking step")
    if args.blade_trim_um is not None and (
        args.slit_ev is None or not all(abs(t) <= 1 for t in args.blade_trim_um)
    ):
        p.error("Blade trims must be within ±1 µm and require --slit-ev")
    if not args.experimental_mesh and (args.scale != 2 or args.section_scale != 2.0):
        p.error("The EELS mesh is fixed. Use --experimental-mesh for a separate convergence study.")
    if args.paired and (args.dispersion not in (480.0, 1600.0) or args.no_sext):
        p.error("--paired requires corrected --dispersion 480 or 1600")
    if args.full_gap and args.slit_ev is not None:
        p.error("--full-gap and --slit-ev select different blade settings")
    if args.standard_focus and (args.dispersion != 480 or args.no_sext or args.paired):
        p.error("--standard-focus requires corrected automatic --dispersion 480")
    if (
        args.dispersion >= 1600.0
        and args.slit_ev is not None
        and args.centre_ev - args.slit_ev / 2 > 14720 / args.dispersion
    ):
        p.error("Selected window misses the zero-loss strip. Use 480 µm/eV for the Si survey.")
    dest = args.output
    if dest.exists():
        p.error("Choose a new exposure directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    limit_worker()
    if args.survey:
        from temsim.fem import normal_default
        from tools.nanoprobe_total_field.eels_mg import survey

        survey(
            dest, beam=None, field=args.field, emitted=args.emitted,
            source_seed=normal_default.SEED if args.source_seed is None else args.source_seed,
        )
        return

    from temsim.fem import eels_joint, eels_mesh, eels_volume

    # Check compatibility before spending time on a new gun/column trace.
    if not args.experimental_mesh:
        if args.field is None:
            eels_mesh.load()
        else:
            eels_volume.read(args.field, require_fixed=True)

    col = args.column
    if col is None:
        from tools.nanoprobe_total_field.eels_column import run_column

        col = dest.with_name(dest.name + "-column")
        options = {k: v for k, v in (("source_seed", args.source_seed), ("seed", args.seed)) if v is not None}
        if args.mono:
            options["mono"] = True
        options.update(source_options(cold_feg=args.cold_feg, mg_feg=args.mg_feg))
        run_column(col, emitted=args.emitted, vacuum=args.vacuum, **options)
    field = args.field
    if field is None:
        field = dest.with_name(dest.name + "-volume.npz")
        eels_volume.save(
            field, args.scale, section_scale=args.section_scale, experimental_mesh=args.experimental_mesh
        )
    # Place the regulated mono reference on the centre pixel pair, as in eels_mg.controls.
    options = {}
    if args.mg_feg and args.mono and args.dispersion == HIGH_GAIN:
        options["strip_centre_loss_ev"] = 0.0
    eels_joint.expose(
        dest,
        col,
        field,
        dispersion=args.dispersion,
        slit_ev=args.slit_ev,
        blade_trim_um=args.blade_trim_um,
        centre_ev=args.centre_ev,
        step=args.step,
        corrected=not args.no_sext,
        full_gap=args.full_gap,
        paired=args.paired,
        standard_focus=args.standard_focus,
        stable_focus=args.stable_focus,
        experimental_mesh=args.experimental_mesh,
        **options,
    )
    r, _ = eels_joint.load_result(dest)
    print(f"{r['detected']:,} verified EELS impacts from {r['column']['emitted']:,} launches", flush=True)


if __name__ == "__main__":
    main()
