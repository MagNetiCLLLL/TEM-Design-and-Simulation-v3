"""Re-evaluate the wave estimate on fixed, weighted specimen states."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np

if __package__:
    from .hybrid_probe import reconstruct, write_json
else:
    from hybrid_probe import reconstruct, write_json

names = [
    "fwhm_nm",
    "d50_nm",
    "d80_nm",
    "d95_nm",
    "alpha95_mrad",
    "sampled_edge_mrad",
    "boundary_fraction",
    "warnings",
]


def assess(landings):
    checks = []
    for n, pitch, count, order, sigma in [
        (512, 0.008, 3, 6, 1.0),
        (1024, 0.004, 3, 6, 1.0),
        (1024, 0.004, 1, 6, 1.0),
        (1024, 0.004, 5, 6, 1.0),
        (1024, 0.004, 3, 4, 1.0),
        (1024, 0.004, 3, 6, 0.75),
        (1024, 0.004, 3, 6, 1.25),
        (1536, 0.004, 3, 6, 1.0),
    ]:
        probe = reconstruct(
            landings, pixels=n, pitch_nm=pitch, energy_bins=count, phase_order=order, smoothing_scale=sigma
        )
        row = dict(
            pixels=n,
            pitch_nm=pitch,
            bins=count,
            order=order,
            smoothing_scale=sigma,
            **{key: probe.metrics[key] for key in names},
        )
        checks.append(row)
        print(n, count, order, sigma, *(round(row[k], 6) for k in names[:-1]), flush=True)
    return checks


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Check angular smoothing, grid and energy-mode sensitivity."
    )
    parser.add_argument("landings", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    with np.load(args.landings, allow_pickle=False) as archive:
        data = dict(archive)
    write_json(
        args.output, dict(landings_sha256=sha256(args.landings.read_bytes()).hexdigest(), runs=assess(data))
    )
