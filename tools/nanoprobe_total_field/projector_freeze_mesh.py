"""Export a Normal B projector grid candidate from geometry only, without any field solve."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from temsim.fem import image_cartridge, projector_field as pf, projector_mesh
from temsim.fem.profiles import default_fem_profile, load_profile


def export(path):
    recipe = pf._extract(load_profile(default_fem_profile()))[-1]
    spec = json.loads(recipe)
    packs = [[pf.Pack(**p) for p in spec["packs"][name]] for name in pf.LENSES]
    r, z = pf._partition(spec, packs, .5, 170.)
    mesh = pf.prepared_mesh(tuple(r), tuple(z))
    mounted = image_cartridge.geometry(.12678343, .65, .055)
    bare = image_cartridge.geometry(.12678343, .65, .055, installed=False)
    with path.open("xb") as stream:
        np.savez_compressed(
            stream, r_m=r, z_m=z, insert_r_mm=mounted.r, insert_theta_rad=mounted.theta,
            insert_z_mm=mounted.z,
            round=json.dumps(projector_mesh.round_record(mesh, recipe, pf.LENSES, .5, 170.), sort_keys=True),
            insert=json.dumps(projector_mesh.insert_record(mounted, bare), sort_keys=True),
        )
    print(f"{path} sha256={sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, help="New file for manual review")
    export(parser.parse_args().path)
