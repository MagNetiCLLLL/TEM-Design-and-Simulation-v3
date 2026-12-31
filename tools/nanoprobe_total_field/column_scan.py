"""Run one AC scan of the live specimen with its already calibrated projector."""
from argparse import ArgumentParser
from pathlib import Path

from temsim.fem.column_receiver import settings
from temsim.fem.column_scan import acquire_scan, raster
from temsim.fem.profiles import load_profile
from temsim.fem.resources import limit_worker


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    for name in ("profile", "illumination", "projection"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--projection-sha256", required=True)
    p.add_argument("--receiver", required=True)
    p.add_argument("--specimen", required=True)
    p.add_argument("--thickness-nm", type=float, default=4.)
    p.add_argument("--seed", type=int, default=731)
    p.add_argument("--shot-seed", type=int, default=6079)
    p.add_argument("--nx", type=int, default=3)
    p.add_argument("--ny", type=int, default=1)
    p.add_argument("--step-nm", type=float, default=.05)
    p.add_argument("--x-nm", type=float, default=0.)
    p.add_argument("--y-nm", type=float, default=0.)
    p.add_argument("--dwell-us", type=float, default=100.)
    args = p.parse_args()
    limit_worker()
    grid = raster(nx=args.nx, ny=args.ny, step_nm=args.step_nm, x_nm=args.x_nm, y_nm=args.y_nm,
                  dwell_us=args.dwell_us, seed=args.shot_seed)
    specimen = settings(args.specimen, args.thickness_nm, args.seed)
    result = acquire_scan(args.output, load_profile(args.profile), args.illumination, args.projection,
                          specimen, args.receiver, grid, projection_sha256=args.projection_sha256)
    print(f"Completed {len(result['points'])} positions at {args.receiver}")


if __name__ == "__main__":
    main()
