"""Check first-order D/I/P1/P2 fits on three field/integration grids."""

import argparse
import json
from pathlib import Path

from temsim.fem.projector import load_columns, receiver_planes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("basis", type=Path)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--objectives", nargs="+", type=float, required=True)
    parser.add_argument("--camera-length-mm", type=float)
    parser.add_argument("--magnification", type=float)
    args = parser.parse_args()
    if args.camera_length_mm is None and args.magnification is None:
        parser.error("Specify a camera length, a magnification, or both")
    targets = {}
    if args.camera_length_mm is not None:
        targets["diffraction"] = args.camera_length_mm / 1000
    if args.magnification is not None:
        targets["imaging"] = args.magnification
    profile = json.loads((args.directory/"working-point.json").read_text())
    edge = json.loads((args.directory/"magnetic2-p2-bore.json").read_text())["hard_edge_lens"]
    column, check, coarse = load_columns(args.basis, profile, edge)
    receivers = receiver_planes(args.basis, profile)
    column.prepare()
    for objective in args.objectives:
        for name, receiver in receivers.items():
            for mode, target in targets.items():
                amps = column.fit(objective, receiver, mode, target, alternate=coarse)
                print(json.dumps(dict(objective=objective, receiver=name, mode=mode, amps=amps.tolist(),
                        rows=[col.matrix(objective, amps, receiver)[0].tolist()
                              for col in (column, check, coarse)])), flush=True)


if __name__ == "__main__":
    main()
