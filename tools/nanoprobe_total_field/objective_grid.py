"""Check matched objective waves at a specified field of view and pixel count."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.cpu_resources import numerical_thread_budget
from temsim.fem.diffraction import _axes
from temsim.fem.large_angle_wave import MAX_ENERGY_BINS, reconstruct

if __package__:
    from .objective_wave import _measure
else:
    from objective_wave import _measure


def inspect(before, after, *, pixels=1536, field_nm=6.144, bins=64, higher_order=False, phase_spread=False,
            parallel=False):
    if type(bins) is not int or not 1 <= bins <= MAX_ENERGY_BINS:
        raise ValueError(f"Select an energy channel count between 1 and {MAX_ENERGY_BINS}")
    if type(pixels) is not int or not 32 <= pixels <= 4096 or not np.isfinite(field_nm) or field_nm <= 2.:
        raise ValueError("Use 32–4096 pixels and a field wider than the outer 1 nm radius cut")
    paths = [folder / "landings.npz" for folder in (before, after)]
    data = []
    for path in paths:
        with np.load(path, allow_pickle=False) as raw:
            data.append(dict(raw))
    for key in ("ray_ids", "current_uA", "energy_eV", "entrance", "parent_ids"):
        if not np.array_equal(data[0][key], data[1][key]):
            raise ValueError(f"Grid replay changed the incident population in {key}")
    pitch = field_nm/pixels
    x, _ = _axes(pixels, pitch)
    controls = {}
    scope = ("Repeat the pupil fit and propagation on the specified grid. A wider field "
             "also reduces the spacing of the angular frequency samples.")
    if higher_order:
        controls.update(map_order=10, phase_order=14, chromatic_order=5)
        scope += " Increase spatial polynomial orders for angular, phase and linear chromatic fits."
    if phase_spread:
        controls.update(phase_spread=True)
        scope += " Include all displacement from the fitted phase gradient in the translation kernel."
    report = dict(schema="objective-pitch-check-v1", pixels=pixels, pitch_nm=pitch,
                  field_size_nm=pitch*pixels, requested_bins=bins,
                  scope=scope)
    def propagate(side, path, rays):
        wave, image = reconstruct(rays, energy_bins=bins, pixels=pixels, pitch_nm=pitch, **controls)
        row = _measure(wave, x, image, len(rays["ray_ids"]), rays["current_uA"].sum()*1.e6)
        row["landings_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        print(side, {k: row[k] for k in ("modes", "d50_nm", "d95_nm", "third_harmonic_fraction",
                                        "alpha95_mrad", "warnings")}, flush=True)
        return row

    sides = ("before", "after")
    if parallel and numerical_thread_budget() >= 2:
        with ThreadPoolExecutor(max_workers=2) as pool:
            report.update(zip(sides, pool.map(propagate, sides, paths, data)))
    else:
        for side, path, rays in zip(sides, paths, data):
            report[side] = propagate(side, path, rays)
    if report["before"]["channels"] != report["after"]["channels"]:
        raise ValueError("Channel weights changed in grid comparison")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--pixels", type=int, default=1536)
    parser.add_argument("--field-nm", type=float, default=6.144, help="Full width of the square propagation grid")
    parser.add_argument("--parallel", action="store_true", help="Allow two simultaneous grids if memory permits")
    parser.add_argument("--bins", type=int, default=64,
                        help=f"Energy channel count from 1 to {MAX_ENERGY_BINS} (default 64)")
    checks = parser.add_mutually_exclusive_group()
    checks.add_argument("--higher-order", action="store_true")
    checks.add_argument("--phase-spread", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new report file")
    result = inspect(args.before, args.after, pixels=args.pixels, field_nm=args.field_nm,
                     bins=args.bins, higher_order=args.higher_order,
                     phase_spread=args.phase_spread, parallel=args.parallel)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(result, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
