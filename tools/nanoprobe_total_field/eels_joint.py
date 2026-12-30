"""Run a Normal B launch and a Si [110] EELS exposure."""

from __future__ import annotations

import argparse
from pathlib import Path

from temsim.fem.resources import limit_worker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--column", type=Path, help="Explicit Normal B gun/Si/projector directory")
    p.add_argument("--field", type=Path, help="Explicit joint 3D field archive")
    p.add_argument("--scale", type=int, choices=(1, 2), default=2, help="Axial mesh refinement")
    p.add_argument("--section-scale", type=float, default=2.0, help="Independent transverse remesh (1 to 3)")
    p.add_argument("--emitted", type=int, choices=(100000, 200000), default=100000)
    p.add_argument("--dispersion", type=float, choices=(65.0, 240.0, 480.0, 1600.0), default=240.0)
    p.add_argument("--slit-ev", type=float)
    p.add_argument("--paired", action="store_true", help="Use a fixed two-mesh EELS profile")
    p.add_argument("--full-gap", action="store_true", help="Control with the survey guard withdrawn")
    p.add_argument("--centre-ev", type=float, default=0.0)
    p.add_argument("--step", type=float, choices=(0.25, 0.5, 1.0), default=0.5)
    p.add_argument(
        "--no-sext", action="store_true", help="Reference with third-harmonic winding currents disabled"
    )
    args = p.parse_args()
    if args.paired and (args.dispersion not in (480.0, 1600.0) or args.no_sext):
        p.error("--paired requires corrected --dispersion 480 or 1600")
    if args.full_gap and args.slit_ev is not None:
        p.error("--full-gap and --slit-ev select different blade settings")
    if args.dispersion == 1600.0 and args.slit_ev is not None and args.centre_ev - args.slit_ev / 2 > 9.2:
        p.error("Selected window misses the zero-loss strip. Use 480 µm/eV for the Si survey.")
    dest = args.output
    if dest.exists():
        p.error("Choose a new exposure directory")
    dest.parent.mkdir(parents=True, exist_ok=True)
    limit_worker()
    from temsim.fem import eels_joint, eels_volume

    col = args.column
    if col is None:
        from tools.nanoprobe_total_field.eels_column import run_column

        col = dest.with_name(dest.name + "-column")
        run_column(col, emitted=args.emitted)
    field = args.field
    if field is None:
        field = dest.with_name(dest.name + "-volume.npz")
        eels_volume.save(field, args.scale, section_scale=args.section_scale)
    eels_joint.expose(
        dest,
        col,
        field,
        dispersion=args.dispersion,
        slit_ev=args.slit_ev,
        centre_ev=args.centre_ev,
        step=args.step,
        corrected=not args.no_sext,
        full_gap=args.full_gap,
        paired=args.paired,
    )
    r, _ = eels_joint.load_result(dest)
    print(f"{r['detected']:,} verified EELS impacts from {r['column']['emitted']:,} launches", flush=True)


if __name__ == "__main__":
    main()
