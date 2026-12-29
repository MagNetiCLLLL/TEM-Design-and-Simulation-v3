"""Build a high-statistics Normal B camera input from two fresh transport blocks.

The integrated source current belongs to the entire beam. Each scramble
independently spans it. Angular refinement preserves the weight of each
base launch and the two scrambles enter the camera with equal weight.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.diffraction import _groups
from temsim.fem.normal_default import matches_relay
from temsim.fem.profiles import (
    default_fem_profile, input_file, load_profile, paired_tip_population, validate_active_fem_profile,
)
from temsim.fem.resources import limit_worker
from temsim.fem.tem_scan import BINS
from temsim.paths import project_root
from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.fem_source_sampling import angular_quadrature

if __package__:
    from . import normal_wave as nw
    from .dual_normal_wave import validate_source
    from .gun_exit_cache import _digest
else:
    import normal_wave as nw
    from dual_normal_wave import validate_source
    from gun_exit_cache import _digest


def verify_orbits(rays, weights, parents, events, survivors, *, offset, turns, scrambles):
    """Match each pooled row to its gun exit and recompute its entrance rotation."""
    size = len(weights)
    count = len(rays["ray_ids"])
    live = np.flatnonzero(events == -1)
    if (turns < 1 or scrambles < 1 or not count or count % turns or len(events) != size
            or survivors.shape != (len(live), 10) or rays["entrance"].shape != (count, 4)):
        raise ValueError("Incomplete gun or angular ledger")
    n = count // turns
    ids = rays["ray_ids"][:n] - offset
    if (np.any(np.diff(ids) <= 0) or not np.isin(ids, live).all()
            or not np.isfinite(rays["end"]).all()):
        raise ValueError("Specimen launches do not match surviving source IDs")
    momentum = survivors[np.searchsorted(live, ids), 3:6]
    square = np.sum(momentum**2, axis=1)
    energy = REST_EV * square / (np.sqrt(1. + square) + 1.)
    expected = weights[ids] / turns / scrambles
    xy = rays["entrance"][:n]
    for k in range(turns):
        part = slice(k*n, (k+1)*n)
        if (not np.array_equal(rays["ray_ids"][part], ids+offset+k*size)
                or not np.array_equal(rays["parent_ids"][part], parents[ids])
                or not np.array_equal(rays["current_uA"][part], expected)):
            raise ValueError("Incorrect pooled ID, parent or quadrature weight")
        if not np.allclose(rays["energy_eV"][part], energy, rtol=0., atol=1.e-9):
            raise ValueError("An energy differs from its individual gun exit")
        angle = k * np.pi / turns
        rotation = np.array([[np.cos(angle), np.sin(angle)], [-np.sin(angle), np.cos(angle)]])
        if not np.allclose(rays["entrance"][part].reshape(-1, 2), xy.reshape(-1, 2) @ rotation,
                           rtol=0., atol=1.e-16):
            raise ValueError("A C3 entrance differs from its launch rotation")
    return dict(confirmed_gun_exits=len(live), confirmed_base_arrivals=n,
                verified_specimen_ids=count, contribution_pA=float(rays["current_uA"].sum()*1.e6))


def verify_run(profile, report, cache, rays, block):
    """Regenerate the tip quadrature independently and verify the cached phase space."""
    source = report["source_sampling"]
    seed, count = source["seed"], source["base_count"]
    if (not matches_relay(report, profile) or nw._sha(cache) != source["gun_cache_sha256"]
            or report["source_sha256"] != profile["source_phase_current_sha256"]
            or report["solution_sha256"] != profile["solution_sha256"]
            or report["electrode_request_sha256"] != profile["electrode_request_sha256"]):
        raise ValueError("Installed Normal B fields, source or gun identity changed")
    cap = load_profile(input_file(profile, "electrodes"))["request"]["cathode_geometry"]
    settings = load_profile(input_file(profile, "source_profile"))
    with np.load(input_file(profile, "original_source"), allow_pickle=False) as data:
        phase, amps, digest = paired_tip_population(data["phase"], data["weight_uA"],
                                                   sampling=settings.get("source_sampling"))
    initial, weights, parents, _ = angular_quadrature(phase, amps, cap["apex_radius_nm"], count, seed)
    with np.load(cache, allow_pickle=False) as gun:
        events, exits = gun["events"], gun["survivors"]
        identity = gun["identity"].item()
        record = json.loads(identity)
        if (record["source"] != digest or record["seed"] != seed
                or record["launches"] != _digest(initial, weights)
                or gun["checksum"].item() != _digest(identity, events, exits, gun["report"].item())):
            raise ValueError("Gun cache differs from the regenerated launch block")
    if not np.allclose([weights.sum(), weights[events == -1].sum()],
                       [profile["source_current_uA"], report["gun_exit_nA"]*.001], rtol=1.e-12, atol=0.):
        raise ValueError("Tip or gun current changed")
    return verify_orbits(rays, weights, parents, events, exits, offset=block*report["emitted"],
                         turns=source["azimuths"], scrambles=len(nw.DUAL_SEEDS))


def energy_summary(energies, weights):
    """Report the actual current distribution and quadrature retained in the camera."""
    labels = _groups(energies, weights, None, BINS, max_bins=BINS)
    mass = np.bincount(labels, weights)
    if len(mass) != BINS or np.any(mass <= 0.):
        raise ValueError("Require 128 populated energy groups")
    mean = np.average(energies, weights=weights)
    centres = np.bincount(labels, (energies-mean)*weights) / mass + mean
    sd = np.sqrt(np.average((energies-mean)**2, weights=weights))
    group_sd = np.sqrt(np.average((centres-mean)**2, weights=mass))
    effective = mass**2 / np.bincount(labels, weights**2)
    return dict(mean_eV=float(mean), sd_eV=float(sd), grouped_sd_eV=float(group_sd),
                retained_variance=float((group_sd/sd)**2), rays=np.bincount(labels).tolist(),
                effective_rays=effective.tolist(), centre_eV=centres.tolist(), current_pA=(mass*1.e6).tolist())


def build(folder, caches, output, check):
    if output.exists() or check.exists():
        raise FileExistsError("Choose a new beam directory and audit report")
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    relay = project_root() / "configs/physics/dual_gap.json"
    rays, row = nw.pool(folder, relay, dual_gap=True)
    runs = [load_profile(folder/str(seed)/"result.json") for seed in nw.DUAL_SEEDS]
    source = row["source"]
    validate_source(source, runs)
    start = 0
    for i, (run, info) in enumerate(zip(runs, row["validation"], strict=True)):
        end = start + run["sample"]
        block = {key: rays[key][start:end] for key in (*nw.MATCH, "end")}
        cache = caches / f"gun{info['seed']}.npz"
        info.update(verify_run(profile, run, cache, block, i),
                    transport=run["transport"], symmetry=run["source_sampling"]["symmetry"])
        start = end
    first = runs[0]
    plan = dict(first["illumination"], count=source["count"], seed=None, seeds=list(nw.DUAL_SEEDS))
    report = {key: first[key] for key in ("source_sha256", "solution_sha256", "electrode_request_sha256",
                                          "field_sha256", "sample_z_mm", "emitted_nA")}
    report.update(schema="dual-normal-pool-v1", illumination=plan, emitted=source["count"],
                  source_sampling=dict(source, method="pooled-angular-quadrature-v1"),
                  sample=source["sample"], sample_nA=source["sample_pA"]*.001,
                  geometric_probe=row["ray"], gun_exit=sum(r["gun_exit"] for r in runs),
                  C2_transmitted=sum(r["C2_transmitted"] for r in runs),
                  gun_exit_nA=float(np.mean([r["gun_exit_nA"] for r in runs])),
                  C2_transmitted_nA=float(np.mean([r["C2_transmitted_nA"] for r in runs])))
    audit = dict(report, schema="normal-b-camera-source-v1", validation=row["validation"],
                 relay_sha256=row["relay_sha256"], energy=energy_summary(rays["energy_eV"], rays["current_uA"]),
                 scope="Counts include correlated angular quadrature nodes. Each transmitted C3 entrance "
                       "has a distinct downstream Lorentz trace. Currents are averaged across scrambles. "
                       "The weighted effective sample size does not account for correlations within a family.")
    rays["entrance_z_m"] = .860
    output.mkdir(parents=True)
    np.savez_compressed(output/"landings.npz", **rays)
    report["landings_sha256"] = audit["landings_sha256"] = nw._sha(output/"landings.npz")
    check.parent.mkdir(parents=True, exist_ok=True)
    nw._save(check, audit)
    nw._save(output/"result.json", report)
    print("Verified pooled Normal B beam", report["geometric_probe"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Transport directories named 29041 and 36960")
    parser.add_argument("caches", type=Path, help="Directory with gun29041.npz and gun36960.npz")
    parser.add_argument("output", type=Path, help="Fresh camera beam directory")
    parser.add_argument("check", type=Path, help="New compact JSON validation report")
    args = parser.parse_args()
    limit_worker()
    build(args.folder, args.caches, args.output, args.check)
