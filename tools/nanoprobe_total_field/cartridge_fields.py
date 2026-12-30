"""Build the common objective, bucking windings and image corrector from geometry."""
import argparse
import json
from pathlib import Path
import time

import numpy as np

from temsim.fem import image_cartridge as mc
from temsim.fem.resources import limit_worker


def load(path):
    from temsim.fem.image_bore import field_digest
    with np.load(path, allow_pickle=False) as archive:
        arrays = dict(archive)
    info = json.loads(str(arrays.pop("info")))
    local = {k[6:]: arrays.pop(k) for k in list(arrays) if k.startswith("local_")}
    if (info["hardware"] != mc.hardware() or info["local_sha256"] != mc.local_digest(local)
            or info["bore_sha256"] != field_digest(arrays)):
        raise ValueError("Cartridge field or dimensions changed")
    return arrays, info, local


def solve(output, refined=False, *, dense_tail=True):
    tic = time.monotonic()
    args = dict(scale=.9, pitch=.035, refined=True) if refined else {}
    fields, info, local = mc.coupled(**args, dense_tail=dense_tail,
                                     experimental_mesh=refined or not dense_tail)
    with output.open("xb") as f:
        np.savez_compressed(f, **fields, info=json.dumps(info),
                            **{"local_"+k:v for k,v in local.items()})
    print(info["unknowns"],info["bore_sha256"],info["grid_r_theta_z"],time.monotonic()-tic,flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--refined", action="store_true")
    p.add_argument("--dense-tail", action=argparse.BooleanOptionalAction, default=True,
                   help="Resolve both external OL fringes separately")
    args = p.parse_args()
    limit_worker()
    solve(args.output, args.refined, dense_tail=args.dense_tail)
