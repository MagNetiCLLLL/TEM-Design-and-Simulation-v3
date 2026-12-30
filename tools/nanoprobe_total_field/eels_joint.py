"""Run the Normal B 100k launch and a Si [110] EELS exposure."""

from __future__ import annotations

import argparse
from pathlib import Path

from temsim.fem.resources import limit_worker


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--column", type=Path, help="Explicit Normal B gun/Si/projector directory")
    p.add_argument("--field", type=Path, help="Explicit joint 3D field archive")
    p.add_argument("--scale", type=int, choices=(1, 2), default=2)
    p.add_argument("--dispersion", type=float, choices=(65.0, 240.0, 480.0), default=240.0)
    p.add_argument("--slit-ev", type=float)
    p.add_argument(
        "--full-gap", action="store_true", help="Control with the 480 um/eV survey guard withdrawn"
    )
    p.add_argument("--centre-ev", type=float, default=0.0)
    p.add_argument("--step", type=float, choices=(0.25, 0.5, 1.0), default=0.5)
    p.add_argument(
        "--no-sext", action="store_true", help="Reference with third-harmonic winding currents disabled"
    )
    args = p.parse_args()
    if args.full_gap and args.slit_ev is not None:
        p.error("--full-gap and --slit-ev select different blade settings")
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
        run_column(col)
    field = args.field
    if field is None:
        field = dest.with_name(dest.name + "-volume.npz")
        eels_volume.save(field, args.scale)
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
    )
    r, _ = eels_joint.load_result(dest)
    print(f"{r['detected']:,} verified EELS impacts from {r['column']['emitted']:,} launches", flush=True)


if __name__ == "__main__":
    main()
