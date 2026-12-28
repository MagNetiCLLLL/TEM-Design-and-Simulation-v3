"""Build the shared finite-element fields for the two image-side trim hexapoles."""
import argparse
import json
from pathlib import Path
import numpy as np

from temsim.fem.image_bore import field_digest
from temsim.fem.image_joint import solve_joint
from temsim.fem.resources import limit_worker
from temsim.paths import project_root


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    limit_worker()
    config = json.loads((project_root()/"configs/physics/normal_projector_band.json").read_bytes())
    entry = next(v for v in config["branches"] if v["mode"]=="imaging")
    args.destination.mkdir(parents=True, exist_ok=False)
    for name, settings in (("nominal", dict(scale=.65, padding=800.)),
                           ("refined", dict(scale=.9, padding=1250., angular_scale=1., radial_pitch=.2))):
        fields, info = solve_joint(entry["hp2_rad"], **settings, shield=True, dense_fringe=True, auxiliary=True)
        info["bore_sha256"] = field_digest(fields)
        print(name, info["bore_sha256"], info["unknowns"], flush=True)
        np.savez_compressed(args.destination/(name+".npz"), **fields, info=json.dumps(info))


if __name__ == "__main__":
    main()
