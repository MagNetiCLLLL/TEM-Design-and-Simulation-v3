"""Paired 30 mrad replay on the actual beam, preserving specimen phase space."""
from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import numpy as np

from temsim.fem import projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker

if __package__:
    from .projector_open_ring import RING_MRAD, displacements_pm, statistics
else:
    from projector_open_ring import RING_MRAD, displacements_pm, statistics


def pair(beam, *, cartridge=False):
    profile = load_profile(default_fem_profile())
    report, rays = pj.trial_trace(beam, profile)
    theta = np.arctan(np.hypot(*rays["end"][:, 2:].T))*1000.
    lo, hi = RING_MRAD
    index = (lo <= theta) & (theta < hi) & (rays["current_uA"] > 0.)
    if not index.any():
        raise ValueError("The requested interval has no specimen rays")
    states = rays["end"][index]
    energy, weights = rays["energy_eV"][index], rays["current_uA"][index]
    starts = states.copy()
    starts[:, :2] *= 1000.
    comparison = dict(
        schema="normal-b-chromatic-paired-ring-v1", landings_sha256=report["landings_sha256"],
        field_sha256=report["field_sha256"], interval_mrad=list(RING_MRAD),
        parent_count=len(np.unique(rays["parent_ids"][index])),
        scope="Open-beam comparison on identical ray IDs, positions, directions and weights. "
              "The diagnostic frozen-energy pass changes energy only after the specimen. "
              "Per-ray vector differences isolate the downstream energy-dependent shift.")
    data = dict(ray_ids=rays["ray_ids"][index], energy_eV=energy, current_uA=weights, theta_mrad=theta[index])
    for tag in ("prior", "new"):
        tracer, rec = pj.solve_projector(profile, report, "imaging", "camera", prior_band=not cartridge and tag=="prior",
                                         prior_chromatic=(tag=="prior" if cartridge else tag=="new"))
        cal = rec["calibration"]
        if rec["validation"]["status"] != "PASS" or len(cal["intermediate_planes"]["images"]) != 4:
            raise ValueError("Invalid imaging conjugate")
        reference = np.full_like(energy, cal["energy_ev"])
        row = comparison[tag] = dict(reference_eV=cal["energy_ev"], signed_A=cal["a"],
                                     rotation_rad=cal["rotation_rad"], joint_sha256=cal["image_corrector"]["joint_sha256"])
        for name, e in (("actual", energy), ("frozen", reference)):
            trace = tracer.trace(starts.copy(), e, keep=1, check_turns=True)
            if not trace.hit.all():
                raise ValueError("Cannot compare with unmatched receiver hits")
            err = displacements_pm(states, trace.final_mm, cal)
            data[tag+"_"+name+"_pm"] = err
            row[name] = statistics(err, e, weights)
        delta = data[tag+"_actual_pm"] - data[tag+"_frozen_pm"]
        row["energy_shift"] = statistics(delta, energy, weights)
    if comparison["prior"]["reference_eV"] != comparison["new"]["reference_eV"]:
        raise ValueError("Reference energy mismatch")
    return comparison, data


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("beam", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--cartridge", action="store_true", help="Use the new physical lens versus the historical trim")
    args = parser.parse_args()
    limit_worker()
    dest = args.destination
    if dest.with_suffix(".json").exists() or dest.with_suffix(".npz").exists():
        parser.error("Choose a fresh output stem")
    results, arrays = pair(args.beam, cartridge=args.cartridge)
    np.savez_compressed(dest.with_suffix(".npz"), **arrays)
    results["sha256"] = sha256(dest.with_suffix(".npz").read_bytes()).hexdigest()
    with dest.with_suffix(".json").open("x", encoding="utf8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for key in ("prior", "new"):
        print(key, results[key]["actual"]["rms_pm"], results[key]["frozen"]["rms_pm"])
