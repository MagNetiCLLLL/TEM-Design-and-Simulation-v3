"""Recompute the fixed-exit paraxial Cc at half the axial integration step."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import effective_source_mm
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.paths import bundled_root

if __package__:
    from .cc_measure import _pencil, _trace
    from .large_angle_aperture import incident
else:
    from cc_measure import _pencil, _trace
    from large_angle_aperture import incident


def subdivide(mesh, electric_z):
    """Retain every original boundary and copy the exact stop to both substeps."""
    z = mesh["z"]
    refined = np.empty(2*len(z)-1)
    refined[::2], refined[1::2] = z, .5*(z[:-1]+z[1:])
    nodes = np.empty(2*len(refined)-1)
    nodes[::2], nodes[1::2] = refined, .5*(refined[:-1]+refined[1:])
    j = np.searchsorted(electric_z, nodes, side="right")-1
    if j.min() < 0 or j.max() >= len(electric_z)-1:
        raise ValueError("Electric grid no longer encloses the column")
    dz = electric_z[j+1]-electric_z[j]
    return dict(mesh, z=refined, radius=np.repeat(mesh["radius"], 2),
                observations=2*mesh["observations"], electric_index=j, electric_dz=dz,
                electric_fraction=(nodes-electric_z[j])/dz)


def measure(cache, count=None, seed=None, *, flux=False, objective=False):
    profile = load_profile(default_fem_profile())
    root = bundled_root() / "docs/nanoprobe/data"
    names = ("cc", "flux") if flux else ("threefold", "cc")
    if objective:
        names = ("flux", "objective")
    if count is None:
        count = 524288 if objective else 262144 if flux else 131072
    if seed is None:
        seed = 98731 if objective else 69847 if flux else 43153
    old, new = [load_profile(root / f"large_angle_{name}/proposal.json") for name in names]
    if (old["field_sha256"] != new["cc_correction"]["baseline_field_sha256"]
            or old["c1_diameter_um"] != new["c1_diameter_um"]):
        raise ValueError("The plans must have a common gun and matched baseline")
    if (flux or objective) and (new["cc_correction"].get("preserve_current") is not True
                 or not new["foil_diameter_um"] >= old["foil_diameter_um"] >= 2.85):
        raise ValueError("Require a current-preserving plan with unchanged or larger C2 aperture")
    mesh, _, rays, _ = incident(profile, cache, count, seed, new["c1_diameter_um"])
    with np.load(input_file(profile, "electric_fem")) as electric:
        half = subdivide(mesh, electric["z"])
    source = effective_source_mm(rays[0])
    pencil = _pencil(mesh["z"][0]-.001*source)
    result = dict(schema="large-angle-cc-convergence-v1", launches=count, seed=seed,
                  effective_object_mm=source, steps=[len(m["radius"]) for m in (mesh, half)],
                  scope="Both grids use the same FEM tables and physical aperture surfaces. "
                        "Only the Runge-Kutta step and field interpolation nodes change.")
    for key, plan in (("before", old), ("after", new)):
        original, refined = [_trace(profile, grid, rays[0][:0], plan, pencil, .25)[0]
                             for grid in (mesh, half)]
        result[key] = dict(field_sha256=plan["field_sha256"], original=original, refined=refined,
                           step_change_mm=refined["cc_mm"]-original["cc_mm"])
        print(key, original["cc_mm"], refined["cc_mm"], flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--flux", action="store_true",
                      help="Compare the Cc and current-preserving fits on 262144 launches with seed 69847")
    mode.add_argument("--objective", action="store_true",
                      help="Compare the current-preserving and objective fits on 524288 launches with seed 98731")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output file")
    limit_worker()
    report = measure(args.gun_cache, flux=args.flux, objective=args.objective)
    with args.output.open("x", encoding="utf8") as out:
        json.dump(report, out, indent=2, allow_nan=False)
        out.write("\n")


if __name__ == "__main__":
    main()
