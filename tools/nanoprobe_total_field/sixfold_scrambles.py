"""One independent source scramble at a time, sharing the same 6.144 nm field."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.signal import resample

if __package__:
    from . import normal_wave as nw
    from .focus_scrambles import read, summarize
    from .outer_audit import disk_integrator
    from .sixfold_search import PRIOR
else:
    import normal_wave as nw
    from focus_scrambles import read, summarize
    from outer_audit import disk_integrator
    from sixfold_search import PRIOR


def measure(rays):
    """Retain the pupil grid and use a 3 pm translation mesh in this sensitivity test."""
    wave, image = nw.reconstruct(rays, pixels=512, pitch_nm=.012, energy_bins=128)
    if wave["modes"] != 128 or wave["warnings"]:
        raise ValueError(f"Scramble energy or angular coverage failed: {wave['warnings']}")
    image = resample(resample(image, 1536, axis=0), 1536, axis=1)/9.
    if (not np.isclose(image.sum(), rays["current_uA"].sum(), rtol=1.e-10, atol=0.)
            or image.min() < -image.max()*1.e-10):
        raise ValueError("Aliasing or current loss in the finer sampling")
    image = np.maximum(image, 0.)
    x, _ = nw._axes(1536, .004)
    spot = nw._spot(x, image)
    center = spot["centroid_xy_nm"]
    enclosed, bound = disk_integrator(x, image, center)
    outer = np.hypot(x-center[0], (x-center[1])[:, None]) > 1.
    third, sixth = nw.harmonics(x, image, center)
    return dict(geometry=summarize(rays), d50_pm=spot["d50_nm"]*1000, d95_pm=spot["d95_nm"]*1000,
                alpha95_mrad=wave["alpha95_mrad"], modes=wave["modes"],
                third_fraction=third, sixth_fraction=sixth, omitted_bound=bound,
                outer_pA=(1.-enclosed(1.))*image.sum()*1.e6,
                outer_peak_pA_nm2=image[outer].max()*1.e6/.004**2)


def check(root, seed):
    previous, original = read(PRIOR, seed)
    current, new = read(root, seed)
    for row, folder in ((previous, PRIOR), (current, root)):
        if (row["source_sampling"]["seed"] != seed or row["relay_sha256"] != nw._sha(folder/"relay.json")
                or len(nw._positions(row)) != 4):
            raise ValueError("Unverified setting or seed")
    if not all(np.array_equal(new[k], original[k]) for k in nw.MATCH):
        raise ValueError("Unmatched source scramble")
    output = root/"analysis"/f"paired_{seed}.json"
    output.parent.mkdir(exist_ok=True)
    row = dict(seed=seed, sample=current["sample"], current_pA=current["sample_nA"]*1000,
               previous_landings_sha256=previous["landings_sha256"], landings_sha256=current["landings_sha256"],
               previous=measure(original), final=measure(new))
    nw._save(output, row)
    print(seed, row["previous"], row["final"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("seed", type=int, choices=nw.SEEDS)
    args = parser.parse_args()
    nw.limit_worker()
    check(args.root, args.seed)
