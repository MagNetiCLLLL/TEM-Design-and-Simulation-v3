"""Replay a Large Angle study on three or four complete angular scrambles.

Cache order is fixed. Each cache is verified against the reconstructed
launches and gun fields by large_angle_aperture.incident. The only reuse
across designs is upstream of the gun exit. All surviving rays participate
in a single full-column history and the same five-waist test.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import restrict_aperture
from temsim.fem.objective_coil import BASIS, SCHEMA
from temsim.fem.objective_grid import refine_mesh
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields

if __package__:
    from .illumination import trace
    from .large_angle_aperture import _pool_current, incident, record_plan
else:
    from illumination import trace
    from large_angle_aperture import _pool_current, incident, record_plan


RUNS = ((1048576, 302781), (524288, 98731), (262144, 69847))
EXTRA_RUN = (262144, 54863)


def _runs(extra_cache):
    return (*RUNS, EXTRA_RUN) if extra_cache is not None else RUNS


def _digest(data):
    return sha256(json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _pool_rays(bundles, source_uA):
    """Offset launch IDs only. Independent scrambles sample the same parent archive."""
    counts = [len(bundle[2]) for bundle in bundles]
    offset = 0
    ids = []
    for exits, entering, weights, parents in bundles:
        if (weights.ndim != 1 or parents.shape != weights.shape or not np.all(weights > 0.)
                or not np.isclose(weights.sum(), source_uA, rtol=1.e-12, atol=0.)
                or entering.shape != (len(exits),) or entering.dtype.kind not in "iu"
                or not len(entering) or np.any(entering >= len(weights)) or np.any(entering < 0)
                or np.any(entering[1:] <= entering[:-1])):
            raise ValueError("Every scramble must supply unique ordered exits and the full source current")
        ids.append(offset+entering)
        offset += len(weights)
    exits, _, weights, parents = zip(*bundles)
    pooled = np.concatenate(weights)
    _pool_current(pooled, counts, source_uA)
    return np.concatenate(exits), np.concatenate(ids), pooled, np.concatenate(parents)


def _gun_report(rows):
    """Each scramble must independently have a single upstream crossover."""
    records = [r["gun_crossovers"] for r in rows]
    intervals = [g["intervals"]["tip_to_gun_exit"] for g in records]
    for r, g, region in zip(rows, records, intervals):
        if (g["status"] != "PASS" or region["status"] != "PASS" or region["median_crossings"] != 1
                or region["particles"] != r["gun_exit"] or region["bounds_mm"] != intervals[0]["bounds_mm"]
                or not np.isclose(region["current_share_by_crossings"].get("1", 0.), 1., rtol=0., atol=1.e-12)):
            raise ValueError("A gun scramble failed the one-crossover check")
    region = dict(between=intervals[0]["between"], bounds_mm=intervals[0]["bounds_mm"],
                  expected_count=1, median_crossings=1, particles=sum(r["gun_exit"] for r in rows),
                  status="PASS")
    return dict(schema="per-scramble-gun-crossings-v1", status="PASS",
                intervals=dict(tip_to_gun_exit=region), runs=records,
                method="All angular scrambles independently passed the gun-exit test. "
                       "The gun path centroids were measured within each scramble.")


def prepare(profile, caches, *, extra_cache=None):
    """Append a distinct net without changing launch IDs in the original three."""
    runs = _runs(extra_cache)
    if extra_cache is not None:
        caches = (*caches, extra_cache)
    if len(caches) != len(runs) or len({p.resolve() for p in caches}) != len(runs):
        raise ValueError("Provide distinct gun caches for all scrambles")
    bundles, rows = [], []
    count = sum(n for n, _ in runs)
    for (n, seed), path in zip(runs, caches):
        local, _, rays, stop = incident(profile, path, n, seed, 200.)
        with np.load(path, allow_pickle=False) as data:
            identity = json.loads(str(data["identity"]))
            checksum = str(data["checksum"])
        if not bundles:
            mesh, c1 = local, stop.copy()
            stops = identity["stops"]
        elif (identity["stops"] != stops or any(not np.array_equal(mesh[k], local[k]) for k in ("z", "radius"))
              or any(stop[k] != c1[k] for k in ("stop_index", "clear_diameter_um", "start_mm", "stop_mm"))):
            raise ValueError("Gun stops, C1 or the column grid changed between scrambles")
        if (len(rays[2]) != n or identity["seed"] != seed
                or any(identity["launches"] == r["source_launches_sha256"] for r in rows)):
            raise ValueError("Unexpected gun launch population")
        rows.append(dict(emitted=n, seed=seed, gun_exit=len(rays[1]), weight=n/count,
                         source_launches_sha256=identity["launches"], cache_checksum=checksum,
                         c1_intercepted=stop["intercepted"], c1_intercepted_nA=stop["intercepted_nA"],
                         gun_crossovers=local["gun_crossovers"]))
        bundles.append(rays)
    pool = _pool_rays(bundles, profile["source_current_uA"])
    mesh["population"] = dict(method="angular_quadrature", runs=[dict(emitted=n, seed=s) for n, s in runs])
    mesh["gun_crossovers"] = _gun_report(rows)
    manifest = [{k: r[k] for k in ("emitted", "seed", "source_launches_sha256")} for r in rows]
    c1.update(stops_sha256=stops, source_launches_sha256=_digest(manifest),
              cache_checksum=_digest([r["cache_checksum"] for r in rows]),
              intercepted=sum(r["c1_intercepted"] for r in rows),
              intercepted_nA=sum(r["weight"]*r["c1_intercepted_nA"] for r in rows))
    return mesh, pool, c1, rows


def _check_plan(plan, old, *, extra_cache=None):
    if (plan["mode"] != "nano_probe_large_angle" or plan["geometry"] != "installed"
            or plan.get("split") is not None or plan["round_only"]
            or plan["objective_field"]["schema"] != SCHEMA or plan["objective_field"]["rk_substeps"] != 8
            or plan["c1_diameter_um"] != 200. or plan["foil_diameter_um"] != 2.85
            or any(plan["lenses_A"][k] != old["lenses_A"][k] for k in ("C1", "C2"))
            or plan["seed"] in {s for _, s in _runs(extra_cache)}):
        raise ValueError("Use a held-out coil FEM design with fixed condensers and the original integration grid")


def validate(plan_path, output, caches, *, extra_cache=None):
    if output.exists():
        raise FileExistsError(output)
    profile = load_profile(default_fem_profile())
    plan_bytes = plan_path.read_bytes()
    plan = json.loads(plan_bytes)
    _check_plan(plan, load_profile(BASIS.with_name("proposal.json")), extra_cache=extra_cache)
    table, diameter = trial_fields(profile, plan)
    mesh, rays, c1, rows = prepare(profile, caches, extra_cache=extra_cache)
    mesh = refine_mesh(mesh, plan["objective_field"])
    # cc_calibration here selects only the same dense observation grid near
    # the second waist as the coil reference. No chromatic pencil is traced.
    mesh.update(capture_large_angle_entrance=True, resolve_early_waists=True, cc_calibration=True)
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [ring for ring in rings if ring["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, diameter)
    output.mkdir(parents=True)
    report = trace(profile, mesh, table, rays, foil, output)
    with np.load(output/"landings.npz", allow_pickle=False) as data:
        ids, current = data["ray_ids"], data["current_uA"]
        if (not np.array_equal(data["parent_ids"], rays[3][ids]) or len(ids) != report["sample"]
                or not np.array_equal(current, rays[2][ids]) or np.any(ids[1:] <= ids[:-1])):
            raise ValueError("Saved landings disagree with the pooled source")
        offset = 0
        for row in rows:
            left, right = np.searchsorted(ids, [offset, offset+row["emitted"]])
            row.update(ray_id_start=offset, sample=int(right-left),
                       contribution_pA=float(current[left:right].sum()*1.e6))
            offset += row["emitted"]
    large = report["large_angle_crossovers"]
    waists = sum(len(x["waist_z_mm"]) for x in large["intervals"].values())
    report["fixed_current_validation"] = dict(
        schema="large-angle-geometric-pool-v1", count=offset, seed=rows[0]["seed"], seeds=[r["seed"] for r in rows],
        runs=rows, c1_stop=c1, c2_diameter_um=diameter, proposal_sha256=sha256(plan_bytes).hexdigest(),
        current_A=plan["current_A"], lenses_A=plan["lenses_A"], training_count=plan["count"],
        training_seed=plan["seed"], column_waists=waists,
        assumption="Each scramble contributes emitted count / total launches of the original current. "
                   "The scalar seed identifies the first scramble only. Parent IDs share the original source. "
                   "Every gun survivor was propagated through one fixed column without post-selection.")
    for key in ("landings", "paths"):
        report[key+"_sha256"] = sha256((output/(key+".npz")).read_bytes()).hexdigest()
    record_plan(plan, report, output)
    print("Specimen", report["sample"], report["sample_nA"]*1.e3, "pA", waists, "waists", flush=True)
    if (large["status"] != "PASS" or waists != 5 or report["C2_transmitted"] != report["sample"]
            or abs(report["geometric_probe"]["alpha95_mrad"]-35.) > 1.):
        raise ValueError("Review the retained trace. Transmission, semiangle or crossover constraints failed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path, nargs="?")
    parser.add_argument("output", type=Path, nargs="?")
    parser.add_argument("--gun-cache", type=Path, nargs=3, required=True,
                        metavar=("SEED302781", "SEED98731", "SEED69847"))
    parser.add_argument("--extra-gun-cache", type=Path, metavar="SEED54863",
                        help="Add 262144 held-out launches for a total of 2097152")
    parser.add_argument("--gun-only", action="store_true",
                        help="Prepare and verify gun caches only. Omit proposal and output.")
    args = parser.parse_args()
    if args.gun_only:
        if args.proposal is not None or args.output is not None:
            parser.error("Omit proposal and output for --gun-only")
    elif args.proposal is None or args.output is None:
        parser.error("Supply both proposal and output for a column trace")
    limit_worker()
    if args.gun_only:
        _, rays, _, _ = prepare(load_profile(default_fem_profile()), args.gun_cache,
                                extra_cache=args.extra_gun_cache)
        print("Verified gun exits", len(rays[1]), "of", len(rays[2]), "launches")
    else:
        validate(args.proposal, args.output, args.gun_cache, extra_cache=args.extra_gun_cache)


if __name__ == "__main__":
    main()
