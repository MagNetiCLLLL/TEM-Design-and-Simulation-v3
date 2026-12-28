"""Reproduce the paired Normal B experiment in a new directory, one worker at a time."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

WORKERS = Path(__file__).resolve().parent
ROOT = WORKERS.parents[1]


def jobs(out: Path, *, cuda=False):
    """Use one verified gun cache per seed at both settings. Never load archived arrivals."""
    drives = {"before": ROOT/"docs/nanoprobe/data/dual_halo/start.json",
              "after": ROOT/"configs/physics/dual_gap.json"}
    yield "replay", out/"gui", "--gun-cache", out/"gun1249.npz"
    yield "gun_diagnostics", out/"gun", "--gun-cache", out/"gun1249.npz"
    yield ("projector_trace", out/"screen", "--detector", "flu_screen", "--target", 50,
           "--incident", out/"gui")
    yield "whole_ray_diagram", out/"gui", out/"screen", out/"Ray-Diagram.png"
    for side, config in drives.items():
        for seed in (1249, 29041, 36960, 44879):
            count, turns = (100000, 1) if seed == 1249 else (131072, 16)
            yield ("normal_transport", config, out/side/str(seed), "--dual-gap", "--count", count,
                   "--seed", seed, "--azimuths", turns, "--gun-cache", out/f"gun{seed}.npz",
                   *(["--cuda"] if cuda else []))
        beam = out/side/"1249"
        if side == "after":
            yield "dual_halo_check", out/"gui", beam, out/"gun", out/"gui-check.json"
        compare_wave = ["--before", out/"beforewave/wave/report.json"] if side == "after" else []
        yield "dual_normal_wave", out/side, config, out/f"{side}wave", "--extended", *compare_wave
        yield "dual_normal_wave", out/side, config, out/f"check_{side}", "--extended", "--unrotated"
        scan = out/f"scan_{side}"
        yield ("si110_image", scan, "--illumination", beam, "--register-peak", "--bins", 3,
               "--samples", 17, "--pixels", 768, "--shot-seed", 4721, "--dwell-us", 1000,
               "--multislice", "cuda-fp64" if cuda else "cpu-fp64")
        compare_scan = ["--compare", out/"haadf/before"] if side == "after" else []
        yield "haadf_resolution", out/"haadf"/side, "--illumination", beam, "--scan", scan, *compare_scan
    yield ("dual_normal_plot", out/"beforewave/wave", out/"afterwave/wave",
           out/"haadf", out/"comparison.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New output directory with room for full landing archives")
    parser.add_argument("--cuda", action="store_true", help="Use the optional FP64 CuPy backends")
    parser.add_argument("--dry-run", action="store_true", help="Print all commands without creating files")
    args = parser.parse_args()
    out = args.output.resolve()
    if not args.dry_run:
        out.mkdir(parents=True, exist_ok=False)
    env = dict(os.environ, TEMSIM_V3_ROOT=str(ROOT), PYTHONPATH=str(ROOT/"src"),
               PYTHONNOUSERSITE="1", PYTHONIOENCODING="utf-8", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1")
    for name, *options in jobs(out, cuda=args.cuda):
        command = [sys.executable, "-u", str(WORKERS/f"{name}.py"), *map(str, options)]
        print(subprocess.list2cmdline(command), flush=True)
        if not args.dry_run:
            subprocess.run(command, cwd=ROOT, env=env, check=True)


if __name__ == "__main__":
    main()
