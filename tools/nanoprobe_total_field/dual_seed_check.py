"""Repeat the 128-band Normal B reconstruction separately for each scramble.

These coarser-grid paired checks test sensitivity to the randomization of
the source. They do not define or replace the pooled acceptance criteria.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from temsim.fem.resources import limit_worker

if __package__:
    from . import dual_normal_wave as dual
else:
    import dual_normal_wave as dual

nw = dual.nw


def single(directory, seed):
    report = nw.load_profile(directory/"result.json")
    path = directory/"landings.npz"
    source = report["source_sampling"]
    if (source["seed"] != seed or source["base_count"] != nw.BASE_COUNT
            or source["azimuths"] != nw.AZIMUTHS or report["landings_sha256"] != nw._sha(path)):
        raise ValueError(f"Unexpected transport or landing file for seed {seed}")
    with np.load(path, allow_pickle=False) as data:
        rays = dict(data)
    nw._check_rays(rays, report)
    wave, axis, image = nw.measure(rays, pixels=768, pitch=.008, bins=128, subcells=1)
    dual._audit_modes(rays, wave, 128)
    origin = dict(landings_sha256=report["landings_sha256"], wave_sha256=None, source=report["geometric_probe"])
    cuts = nw.describe(origin, (axis, image, wave["centroid_xy_nm"]))
    return dict(seed=seed, landings_sha256=report["landings_sha256"], field_sha256=report["field_sha256"],
                gun_cache_sha256=source["gun_cache_sha256"], sample_pA=wave["sample_pA"],
                d50_pm=1000.*cuts["d50_nm"], d95_pm=1000.*cuts["d95_nm"], fwhm_pm=1000.*wave["fwhm_nm"],
                outside_1nm_pA=cuts["outer"]["1.00"]["current_pA"],
                peak_1nm_pA_nm2=wave["tails"]["1.00"]["peak_pA_nm2"], warnings=wave["warnings"])


def assemble(folder, work):
    reports = [nw.load_profile(folder/(name+"wave")/"wave/report.json") for name in ("before", "after")]
    dual.compare(*reports)
    pairs = []
    for i, seed in enumerate(nw.FOUR_DUAL_SEEDS):
        pair = {}
        for name, report in zip(("before", "after"), reports, strict=True):
            row = nw.load_profile(work/f"{name}-{seed}.json")
            run = report["source"]["runs"][i]
            if (row["seed"] != seed or run["seed"] != seed
                    or row["field_sha256"] != report["field_sha256"]
                    or row["landings_sha256"] != report["validation"][i]["landings_sha256"]
                    or row["gun_cache_sha256"] != run["gun_cache_sha256"]
                    or not np.isclose(row["sample_pA"], run["sample_pA"], rtol=1.e-12, atol=0.)):
                raise ValueError(f"Unmatched seed {seed} at {name}")
            pair[name] = row
        pairs.append(pair)
    return dict(schema="normal-b-scramble-sensitivity-v1", pixels=768, pitch_nm=.008, energy_groups=128,
                scope="Each scramble retains its own full current and all 16 azimuths. Paired sensitivity only.",
                pairs=pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Completed verify_dual_halo.py --four working directory")
    args = parser.parse_args()
    limit_worker()
    work = args.folder/"per_seed"
    work.mkdir(exist_ok=False)
    for seed in nw.FOUR_DUAL_SEEDS:
        for name in ("before", "after"):
            nw._save(work/f"{name}-{seed}.json", single(args.folder/name/str(seed), seed))
    nw._save(args.folder/"per_seed.json", assemble(args.folder, work))


if __name__ == "__main__":
    main()
