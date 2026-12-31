"""Observe the selected receiver of an existing FEM column without changing its settings."""
import argparse
from pathlib import Path

from temsim.fem.column_receiver import acquire, settings, RECEIVERS
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--illumination", required=True, type=Path)
    parser.add_argument("--projection", required=True, type=Path)
    parser.add_argument("--specimen", choices=("vacuum", "amorphous_carbon"), required=True)
    parser.add_argument("--receiver", choices=RECEIVERS, help="Read this receiver at unchanged projection currents")
    parser.add_argument("--thickness-nm", type=float, default=4.)
    parser.add_argument("--seed", type=int, default=731)
    parser.add_argument("--exposure-ms", type=float, default=1000.)
    parser.add_argument("--shot-seed", type=int, default=41471)
    args = parser.parse_args()
    limit_worker()
    result = acquire(args.output, load_profile(args.profile), args.illumination, args.projection,
                     settings(args.specimen, args.thickness_nm, args.seed),
                     exposure_ms=args.exposure_ms, shot_seed=args.shot_seed, receiver=args.receiver)
    print(result["detector"], result["frame"]["stats"]["counts"])


if __name__ == "__main__":
    main()
