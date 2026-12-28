"""Check changes per paired scramble without treating the azimuths as independent draws."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

if __package__:
    from .focus_validation import PRIOR, center, nw, planes
else:
    from focus_validation import PRIOR, center, nw, planes


def summarize(rays):
    g = nw.geometry(rays)
    return dict(c50_mm={order:v["terms"]["C50"]["value_nm"]*1.e-6
                        for order,v in g["polar"]["fits"].items()},
                orders_pm={k:v*1000 for k,v in g["order_rms_nm"].items()},
                third_pm=g["threefold_rms_nm"]*1000, sixth_pm=g["sixfold_rms_nm"]*1000)


def read(root, seed):
    folder = root/"after"/str(seed)
    row = nw.load_profile(folder/"result.json")
    if row["landings_sha256"] != nw._sha(folder/"landings.npz"):
        raise ValueError("The landing file has changed")
    with np.load(folder/"landings.npz", allow_pickle=False) as data:
        rays = dict(data)
    nw._check_rays(rays, row)
    return row, rays


def check(root, seed):
    row, rays = read(root, seed)
    before, original = read(PRIOR, seed)
    if (row["source_sampling"]["seed"] != seed or before["source_sampling"]["seed"] != seed
            or not all(np.array_equal(rays[k],original[k]) for k in nw.MATCH)):
        raise ValueError("Unmatched scramble")
    item = dict(seed=seed, current_pA=row["sample_nA"]*1.e3, count=row["sample"],
                previous=summarize(original), nominal=summarize(rays))
    for case, current in (("focused", "relay"), ("moved", "shifted")):
        state = planes.prepare(root/(current+".json"))
        shifted = current == "shifted"
        if state.field_sha256 != (row["shifted"] if shifted else row)["field_sha256"]:
            raise ValueError("Mismatched field")
        inputs = (dict(rays, end=rays["shifted_end"], axial_field_T=rays["shifted_axial_field_T"])
                  if shifted else rays)
        z, output = center(state, inputs)
        item[case] = dict(dz_nm=z, **summarize(output))
    dest = root/"analysis"/f"paired_{seed}.json"
    dest.parent.mkdir(exist_ok=True)
    nw._save(dest,item)
    return item


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=nw.SEEDS)
    args = parser.parse_args()
    nw.limit_worker()
    print(check(args.root, args.seed))
