"""Extract axial fields for the post-specimen linear Hard-Edge FEM relay.

The normal transport table ends inside the objective. Reuse the assembled
magnetic mesh and solve each relevant winding independently. A vacuum bore
continuation removes the piecewise FEM gradient jumps along the axis.
"""
import argparse
import os
from pathlib import Path

import numpy as np


def extract(directory, output):
    os.environ["TEMSIM_NANOPROBE_FEM_OUTPUT"] = str(directory.resolve())
    from common import OUT, inputs, read, sha
    from magnetic import setup, linear_winding_solutions
    from bore import cylinder
    from temsim.physics.hard_edge_lens import window_mask
    from temsim.optics.direct_alignment import PROJECTOR_KEYS
    from temsim.fem.projector import receiver_metadata
    from temsim.fem.profiles import validate_active_fem_profile

    recipe, drives = inputs()
    profile = read(OUT / "working-point.json")
    validate_active_fem_profile(profile)
    planes = receiver_metadata(profile)
    receipt = read(OUT / "magnetic2-p2-bore.json")
    settings = receipt["hard_edge_lens"]
    windows = {w["source"]: w for w in settings["windows"]}
    keys = ("objective_lens", *PROJECTOR_KEYS)
    selected = {k for k in windows if k.split("/")[0] in keys}
    mesh, space, _, _, _, mu, _, _, meta = setup(2, 2)
    print("Solving", space.ndof, "DOFs for", sorted(selected), flush=True)
    arrays = dict(mesh_sha256=sha(OUT / "mesh2.vol.gz"), basis_sha256=settings["basis_sha256"])
    for key, u, _ in linear_winding_solutions(mesh, space, mu, meta, recipe, drives, 2, selected=selected):
        print("Sampling", key, flush=True)
        owner = key.split("/")[0]
        window = windows[key]
        # Endcaps are well outside the retained hard-edge interval.
        radius_mm = min(6., .9 * window["bore_radius_mm"])
        start, end = window["window_from_tip_mm"]
        z0, z1 = np.floor(start - 4*radius_mm)*.001, np.ceil(end + 4*radius_mm)*.001
        excitation = recipe, {k: drives[k] if k == key else 0. for k in drives}
        for pitch, nr, na in ((.03125, 81, 64), (.015625, 161, 128)):
            z, field = cylinder(mesh, u, z0, z1, .001*radius_mm, .001*pitch, nr, na, excitation,
                                axial_only=True)
            mask = window_mask(z, [window], settings["shield_planes_from_tip_mm"],
                               settings["edge_smoothing_mm"])
            field_per_amp = field / drives[key]
            label = f"{owner}_{pitch}"
            if label in arrays:
                np.testing.assert_array_equal(z, arrays[label][:, 0])
                arrays[label][:, 1] += field_per_amp
            else:
                arrays[label] = np.column_stack((z, field_per_amp, mask))
        selected.remove(key)
    if selected or any(f"{key}_0.015625" not in arrays for key in keys):
        raise ValueError("Incomplete objective and projector basis")
    np.savez_compressed(output, **arrays, **planes)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="Nanoprobe magnetic mesh and excitation directory")
    parser.add_argument("output", type=Path, help="Local .npz axial response archive")
    args = parser.parse_args()
    extract(args.directory, args.output)
