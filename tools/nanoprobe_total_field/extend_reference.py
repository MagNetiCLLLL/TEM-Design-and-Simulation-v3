"""Extend the previous Large Angle reference by one independently traced net.

Use --gun-cache and --extra-gun-cache in the same order as geometric_population.
The specimen and entrance arrays are exact unions, with absolute weights
regenerated from the same four gun quadratures as the candidate. The two
measured five-waist histories remain separate. Legacy readers display the
larger cohort's measured positions, never interpolated or pooled positions.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import restrict_aperture
from temsim.fem.objective_grid import refine_mesh
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.paths import bundled_root
from temsim.physics.fem_source_sampling import landing_metrics

if __package__:
    from . import geometric_population as pop
    from .geometric_wave import _array_digest, _sha
    from .illumination import trace
    from .large_angle_aperture import record_plan
else:
    import geometric_population as pop
    from geometric_wave import _array_digest, _sha
    from illumination import trace
    from large_angle_aperture import record_plan


REFERENCE = bundled_root() / "docs/nanoprobe/data/large_angle_geometric"
STATES = ("ray_ids", "parent_ids", "current_uA", "energy_eV", "entrance", "end")
SCOPE = ("Two independent full-column histories in the same fixed reference field. "
         "The legacy waist coordinates are measured on the first three "
         "scrambles together. The fourth scramble has a separate waist survey. "
         "Only the specimen and entrance data are pooled. No pooled waist coordinates were estimated.")


def _require(ok, problem):
    if not ok:
        raise ValueError(problem)


def _manifest(rows, stop):
    """Recreate one cohort's original gun metadata using the verified cache identities."""
    total = sum(row["emitted"] for row in rows)
    rows = [dict(row, weight=row["emitted"]/total) for row in rows]
    ids = [{k: row[k] for k in ("emitted", "seed", "source_launches_sha256")} for row in rows]
    c1 = dict(stop, source_launches_sha256=pop._digest(ids),
              cache_checksum=pop._digest([r["cache_checksum"] for r in rows]),
              intercepted=sum(r["c1_intercepted"] for r in rows),
              intercepted_nA=sum(r["weight"]*r["c1_intercepted_nA"] for r in rows))
    sampling = dict(method="angular_quadrature", runs=[dict(emitted=r["emitted"], seed=r["seed"]) for r in rows])
    return rows, c1, sampling


def _cohort(rays, rows, first):
    """Recover full-current weights. Pooled fractions 1/2, 1/4, 1/8, 1/8 are exact binary shifts."""
    exits, entering, weights, parents = rays
    n = sum(row["emitted"] for row in rows)
    lo, hi = np.searchsorted(entering, [first, first+n])
    original = np.empty(n, dtype=weights.dtype)
    pos = 0
    for row in rows:
        size = row["emitted"]
        fraction = size/len(weights)
        _require(fraction in (.5, .25, .125), "Require the four specified angular nets")
        original[pos:pos+size] = weights[first+pos:first+pos+size]/fraction*(size/n)
        pos += size
    return exits[lo:hi], entering[lo:hi]-first, original, parents[first:first+n]


def _waists(report):
    survey = report["large_angle_crossovers"]
    regions = survey["intervals"].values()
    waists = [z for row in regions for z in row["waist_z_mm"]]
    _require(survey["status"] == "PASS" and len(waists) == 5
             and all(row["status"] == "PASS" and len(row["waist_z_mm"]) == row["expected_count"]
                     and all(row["bounds_mm"][0] < z < row["bounds_mm"][1] for z in row["waist_z_mm"])
                     for row in regions), "Require five measured column waists in each independent history")
    return waists


def _annotate(rows, ids, current):
    start = 0
    for row in rows:
        left, right = np.searchsorted(ids, [start, start+row["emitted"]])
        row.update(ray_id_start=start, sample=int(right-left), contribution_pA=float(current[left:right].sum()*1.e6))
        start += row["emitted"]


def _save(folder, report, plan, digest, stop, rows, rays, paths, scope):
    if paths is not None:
        np.savez_compressed(folder/"landings.npz", **rays)
        np.savez_compressed(folder/"paths.npz", **paths)
    _annotate(rows, rays["ray_ids"], rays["current_uA"])
    report["fixed_current_validation"] = dict(
        schema="large-angle-geometric-pool-v1", count=report["emitted"], seed=rows[0]["seed"],
        seeds=[row["seed"] for row in rows], runs=rows, c1_stop=stop, c2_diameter_um=2.85,
        proposal_sha256=digest, current_A=plan["current_A"], lenses_A=plan["lenses_A"],
        training_count=plan["count"], training_seed=plan["seed"], column_waists=len(_waists(report)),
        assumption=scope)
    for key in ("landings", "paths"):
        report[key+"_sha256"] = _sha(folder/(key+".npz"))
    record_plan(plan, report, folder)


def _fourth(folder, profile, plan, digest, table, mesh, stop, row, rays):
    """Trace each additional gun survivor on the original grid with both physical stops."""
    rows, c1, sampling = _manifest([row], stop)
    grid = refine_mesh(mesh, plan["objective_field"])
    grid.update(population=sampling, gun_crossovers=pop._gun_report(rows), capture_large_angle_entrance=True,
                resolve_early_waists=True, cc_calibration=True)
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [r for r in rings if r["key"] == "condenser_aperture_2"]
    restrict_aperture(grid, foil, plan["foil_diameter_um"])
    folder.mkdir()
    report = trace(profile, grid, table, rays, foil, folder)
    with np.load(folder/"landings.npz", allow_pickle=False) as f:
        arrivals = dict(f)
    _save(folder, report, plan, digest, c1, rows, arrivals, None,
          "Independent fourth net. Original full current. All gun survivors were traced to a stop or the specimen.")


def _read(folder, profile, plan, digest, rows, stop, rays):
    """Bind every cohort to its archived field, validated gun exits, parent IDs and absolute charge."""
    rows, c1, sampling = _manifest(rows, stop)
    _, entering, weights, parents = rays
    report, data = trial_trace(folder, profile)
    fixed = report["fixed_current_validation"]
    expected = dict(plan, seed=rows[0]["seed"], count=len(weights), fixed_current_source=digest)
    _require(report["illumination"] == expected == load_profile(folder/"proposal.json")
             and fixed["proposal_sha256"] == digest and fixed["current_A"] == plan["current_A"]
             and fixed["lenses_A"] == plan["lenses_A"] and fixed["c2_diameter_um"] == 2.85
             and fixed["training_count"] == plan["count"] and fixed["training_seed"] == plan["seed"]
             and report["source_sha256"] == profile["source_phase_current_sha256"]
             and report["solution_sha256"] == profile["solution_sha256"]
             and report["electrode_request_sha256"] == profile["electrode_request_sha256"],
             "Reference design, physical stops, field or source changed")
    _require(report["source_sampling"] == sampling and report["gun_crossovers"] == pop._gun_report(rows)
             and fixed["c1_stop"] == c1 and fixed["seeds"] == [r["seed"] for r in rows]
             and fixed["seed"] == rows[0]["seed"] and fixed["count"] == len(weights) == report["emitted"]
             and report["gun_exit"] == len(entering) and fixed["column_waists"] == len(_waists(report)),
             "Gun identities, crossover counts or launch manifest disagree")
    ids, current = data["ray_ids"], data["current_uA"]
    n = report["sample"]
    _require(set(data) == {*STATES, "entrance_z_m", "axial_field_T"}
             and all(np.isfinite(v).all() for v in data.values())
             and ids.shape == current.shape == data["parent_ids"].shape == data["energy_eV"].shape == (n,)
             and data["end"].shape == data["entrance"].shape == (n, 4)
             and ids.dtype.kind in "iu" and 0 < n == report["C2_transmitted"]
             and np.all(ids[1:] > ids[:-1]) and np.isin(ids, entering, assume_unique=True).all()
             and np.array_equal(current, weights[ids]) and np.array_equal(data["parent_ids"], parents[ids])
             and np.all(data["energy_eV"] > 0.) and float(data["entrance_z_m"]) == .860,
             "Invalid arrival IDs, entrance, energies, coordinates, parents or original weights")
    _annotate(rows, ids, current)
    _require(fixed["runs"] == rows and 34. <= report["geometric_probe"]["alpha95_mrad"] <= 36.
             and np.allclose([report["emitted_nA"], report["gun_exit_nA"], report["sample_nA"],
                              report["C2_transmitted_nA"], report["geometric_probe"]["sample_pA"]*.001],
                             1.e3*np.array([weights.sum(), weights[entering].sum(), *([current.sum()]*3)]),
                             rtol=1.e-12, atol=0.), "The cohort flux or angular constraint changed")
    _require(report["paths_sha256"] == _sha(folder/"paths.npz"), "Display path checksum mismatch")
    with np.load(folder/"paths.npz", allow_pickle=False) as f:
        paths = dict(f)
    shown = paths["source_ids"]
    _require(str(paths["field_sha"]) == report["field_sha256"] and len(np.unique(shown)) == len(shown)
             and paths["xy_mm"].shape == (len(shown), report["observation_planes"], 2)
             and np.all(np.isin(shown, entering)) and np.array_equal(np.isin(shown, ids), paths["groups"] == 3),
             "Display paths do not belong to the validated cohort")
    return report, data, paths


def _receipt(folder, report, start, total):
    return dict(ray_id_start=start, emitted=report["emitted"], sample=report["sample"],
                weight=report["emitted"]/total, standalone_pA=report["sample_nA"]*1000.,
                waist_z_mm=_waists(report), large_angle_crossovers=report["large_angle_crossovers"],
                result_sha256=_sha(folder/"result.json"), field_sha256=report["field_sha256"],
                landings_sha256=report["landings_sha256"], paths_sha256=report["paths_sha256"])


def _combine(first, fourth, rays, mesh, archive, extension):
    a, x, p = first
    b, y, q = fourth
    shared = ("source_sha256", "solution_sha256", "field_sha256", "electrode_request_sha256",
              "column_interpolation", "gun_exit_z_mm", "sample_z_mm", "column_grid_nodes",
              "observation_planes", "maximum_observation_step_mm")
    _require(all(a[k] == b[k] for k in shared) and np.array_equal(p["z_mm"], q["z_mm"])
             and all(np.array_equal(x[k], y[k]) for k in ("entrance_z_m", "axial_field_T")),
             "The two reference traces must share physical, field and observation grids")
    for key, region in a["large_angle_crossovers"]["intervals"].items():
        other = b["large_angle_crossovers"]["intervals"][key]
        _require(all(region[k] == other[k] for k in ("bounds_mm", "expected_count", "between")),
                 "Incompatible crossover intervals")
    _, entering, weights, parents = rays
    split, total = a["emitted"], len(weights)
    ids = np.concatenate((x["ray_ids"], split+y["ray_ids"]))
    _require(split+b["emitted"] == total and a["gun_exit"]+b["gun_exit"] == len(entering)
             and np.all(ids[1:] > ids[:-1]), "Unexpected population size or overlap")
    data = dict(ray_ids=ids, parent_ids=parents[ids], current_uA=weights[ids],
                axial_field_T=x["axial_field_T"], entrance_z_m=x["entrance_z_m"])
    for k in ("entrance", "energy_eV", "end"):
        data[k] = np.concatenate((x[k], y[k]))
    paths = dict(source_ids=np.concatenate((p["source_ids"], split+q["source_ids"])),
                 groups=np.concatenate((p["groups"], q["groups"])), z_mm=p["z_mm"],
                 xy_mm=np.concatenate((p["xy_mm"], q["xy_mm"])), field_sha=p["field_sha"])
    records = [_receipt(archive, a, 0, total), _receipt(extension, b, split, total)]
    current = data["current_uA"]
    for record in records:
        off = record["ray_id_start"]
        left, right = np.searchsorted(ids, [off, off+record["emitted"]])
        contribution = float(current[left:right].sum()*1.e6)
        _require(right-left == record["sample"] and np.isclose(
            contribution, record["weight"]*record["standalone_pA"], rtol=1.e-12, atol=0.),
            "The two independent specimen currents were not preserved")
        record["contribution_pA"] = contribution
        print("Cohort", record["emitted"], "launches, measured waists", record["waist_z_mm"], flush=True)
    probe = landing_metrics(data["end"], current, data["parent_ids"])
    _require(34. <= probe["alpha95_mrad"] <= 36., "Combined geometric semiangle outside band")
    transmission = float(current.sum()/weights.sum())
    report = {k: a[k] for k in shared}
    report.update(schema="temsim-extended-reference-v1", interpretation=SCOPE,
                  source_sampling=mesh["population"], gun_crossovers=mesh["gun_crossovers"],
                  emitted=total, emitted_nA=float(weights.sum()*1.e3), gun_exit=len(entering),
                  gun_exit_nA=float(weights[entering].sum()*1.e3), sample=len(ids), C2_transmitted=len(ids),
                  sample_nA=float(current.sum()*1.e3), C2_transmitted_nA=float(current.sum()*1.e3),
                  transmission_fraction=transmission, C2_transmission_fraction=transmission,
                  geometric_probe=probe, reference_cohorts=records,
                  large_angle_crossovers=dict(a["large_angle_crossovers"], scope=SCOPE,
                                              measured_launches=split, pooled_history=False))
    return report, data, paths


def extend(output, caches, extra_cache, *, fourth=None):
    if output.exists():
        raise FileExistsError(output)
    if not all(path.is_file() for path in (*caches, extra_cache)):
        raise ValueError("Prepare all four independently verified gun caches first")
    profile = load_profile(default_fem_profile())
    plan_path = REFERENCE/"proposal.json"
    plan, digest = load_profile(plan_path), _sha(plan_path)
    pop._check_plan(plan, load_profile(pop.BASIS.with_name("proposal.json")), extra_cache=extra_cache)
    table, diameter = trial_fields(profile, plan)
    _require(diameter == 2.85, "Reference C2 aperture changed")
    mesh, rays, stop, rows = pop.prepare(profile, caches, extra_cache=extra_cache)
    archive = REFERENCE/"after"
    verified = load_profile(REFERENCE/"wave_after/report.json")
    _require(verified["result_sha256"] == _sha(archive/"result.json")
             and verified["proposal_sha256"] == digest and verified["field_sha256"] == plan["field_sha256"],
             "The archived three-net validation changed since the reference wave was recorded")
    first = _read(archive, profile, plan, digest, rows[:-1], stop, _cohort(rays, rows[:-1], 0))
    _require(all(_array_digest(first[1][k]) == h for k, h in verified["source"]["matched_sha256"].items()),
             "Archived arrivals differ from the previous wave input")
    subset = _cohort(rays, rows[-1:], first[0]["emitted"])
    output.mkdir(parents=True)
    if fourth is None:
        fourth = output/"fourth"
        _fourth(fourth, profile, plan, digest, table, mesh, stop, rows[-1], subset)
    second = _read(fourth, profile, plan, digest, rows[-1:], stop, subset)
    report, data, paths = _combine(first, second, rays, mesh, archive, fourth)
    _save(output, report, plan, digest, stop, rows, data, paths, SCOPE)
    print("Combined specimen", report["sample"], report["sample_nA"]*1.e3, "pA", flush=True)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New directory for the extended reference")
    parser.add_argument("--gun-cache", type=Path, nargs=3, required=True,
                        metavar=("SEED302781", "SEED98731", "SEED69847"))
    parser.add_argument("--extra-gun-cache", type=Path, required=True, metavar="SEED54863")
    parser.add_argument("--fourth", type=Path, help="Reuse the verified fourth/ trace from an earlier extension")
    args = parser.parse_args()
    limit_worker()
    extend(args.output, args.gun_cache, args.extra_gun_cache, fourth=args.fourth)


if __name__ == "__main__":
    main()
