"""Measure a dual-gap Normal beam from two, three or four audited transport runs."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from temsim.fem.profiles import load_profile
from temsim.fem.resources import limit_worker

if __package__:
    from . import normal_wave as nw
    from .normal_default_wave import _audit_modes
else:
    import normal_wave as nw
    from normal_default_wave import _audit_modes


def validate_source(source, runs, *, extended=False, four=False):
    """Check the full tip current and the averaging rule at both physical stops."""
    same = ("source_sha256", "solution_sha256", "electrode_request_sha256", "sample_z_mm",
            "field_sha256", "relay_sha256", "emitted")
    seeds = nw.dual_seeds(extended=extended, four=four)
    if (len(runs) != len(seeds) or len(source["runs"]) != len(runs)
            or any(any(row[k] != runs[0][k] for k in same) for row in runs)
            or any(not np.isclose(row["emitted_nA"], runs[0]["emitted_nA"], rtol=1.e-12, atol=0.)
                   for row in runs)
            or [r["source_sampling"]["seed"] for r in runs] != list(seeds)
            or len({r["source_sampling"]["gun_cache_sha256"] for r in runs}) != len(runs)
            or any(r["C2_transmitted"] != r["sample"] or r["sample"] > r["gun_exit"]
                   or not 0. < r["sample_nA"] <= r["gun_exit_nA"] <= r["emitted_nA"] for r in runs)
            or sum(r["emitted"] for r in runs) != source["count"]
            or sum(r["sample"] for r in runs) != source["sample"]
            or not np.isclose(source["sample_pA"], np.mean([r["sample_nA"] for r in runs])*1000.,
                              rtol=1.e-12, atol=0.)):
        raise ValueError("Incompatible or incorrectly weighted dual-gap populations")


def solve(folder, relay, output, *, unrotated=False, extended=False, four=False):
    if output.exists():
        raise FileExistsError(output)
    seeds = nw.dual_seeds(extended=extended, four=four)
    rays, row = nw.pool(folder, relay, dual_gap=True, unrotated=unrotated, extended=extended, four=four)
    if unrotated:
        row.update(geometry="split_return",
                   scope="Source-only sensitivity check, original azimuths and weights from the same "
                         "scrambles. Alternate fit orders and sampling.")
        return nw.evaluate(output, rays, row, "split_return", alternate=True, audit_modes=_audit_modes)
    runs = [load_profile(folder/str(seed)/"result.json") for seed in seeds]
    source = row["source"]
    validate_source(source, runs, extended=extended, four=four)
    output.mkdir(parents=True)
    first = runs[0]
    row.update(geometry="split_return", current_A=first["illumination"]["current_A"],
               sample_z_mm=first["sample_z_mm"], foil_diameter_um=first["illumination"]["foil_diameter_um"],
               scope="Independent Sobol scrambles, each with correlated angular quadrature. "
                     "One separate full-field relay trace per C3 entrance. No selection by energy.")
    for info, r in zip(row["validation"], runs, strict=True):
        info.update(transport=r["transport"], symmetry=r["source_sampling"]["symmetry"])
    # Preserve exact rays for downstream scans. IDs include the seed block, while
    # source parent IDs stay in the same physical tip archive across all blocks.
    rays["entrance_z_m"] = .860
    np.savez_compressed(output/"landings.npz", **rays)
    row["landings_sha256"] = nw._sha(output/"landings.npz")
    plan = dict(first["illumination"], count=source["count"], seed=None, seeds=list(seeds))
    report = {k:first[k] for k in ("source_sha256", "solution_sha256", "electrode_request_sha256",
                                  "field_sha256", "sample_z_mm", "emitted_nA")}
    report.update(schema="dual-normal-pool-v1", illumination=plan, emitted=source["count"],
                  source_sampling=dict(source, method="pooled-angular-quadrature-v1"),
                  sample=source["sample"], sample_nA=source["sample_pA"]*.001,
                  landings_sha256=row["landings_sha256"], geometric_probe=row["ray"])
    nw._save(output/"result.json", report)
    return nw.evaluate(output/"wave", rays, row, "split_return", audit_modes=_audit_modes)


def compare(a, b):
    """C1/C2 change the admitted subset. Pair launches, never force equal survivor currents."""
    def sampling(row):
        source = row["source"]
        return (source["count"], source["base_count"], source["azimuths"], row["sample_z_mm"],
                [(r["seed"], r["launches"], r["base_gun_exit"], r["gun_cache_sha256"]) for r in source["runs"]])

    def valid_pool(row):
        source = row["source"]
        runs = source["runs"]
        seeds = tuple(r["seed"] for r in runs)
        size = nw.BASE_COUNT * nw.AZIMUTHS
        return (seeds in (nw.DUAL_SEEDS, nw.EXTENDED_DUAL_SEEDS, nw.FOUR_DUAL_SEEDS)
                and len(row["validation"]) == len(seeds)
                and source["azimuths"] == nw.AZIMUTHS
                and source["base_count"] == nw.BASE_COUNT * len(seeds)
                and source["count"] == size * len(seeds)
                and len({r["gun_cache_sha256"] for r in runs}) == len(seeds)
                and all(r["launches"] == size and 0. < r["sample_pA"] for r in runs)
                and np.isclose(source["sample_pA"], np.mean([r["sample_pA"] for r in runs]),
                               rtol=1.e-12, atol=0.)
                and np.isclose(row["wave"]["sample_pA"], source["sample_pA"], rtol=1.e-12, atol=0.)
                and (seeds == nw.DUAL_SEEDS
                     or (source["sample"] == sum(r["sample"] for r in runs)
                         and source["sample"] > size * len(nw.DUAL_SEEDS)
                         and 0. < (row["wave"].get("fwhm_nm") or 0.) < np.inf)))

    if (sampling(a) != sampling(b) or a["field_sha256"] == b["field_sha256"]
            or not valid_pool(a) or not valid_pool(b)
            or any(a["wave"][k] != b["wave"][k] for k in
                   ("modes", "pitch_nm", "pixels", "map_order", "phase_order", "chromatic_order"))
            or any(r["geometry"] != "split_return" or r["foil_diameter_um"] != 100.
                   or r["source"]["sample"] <= 2_000_000 or r["wave"]["modes"] != 128
                   or any(len(v["waists_mm"]) != 4 for v in r["validation"]) for r in (a, b))
            or any(not 29. <= b[k]["alpha95_mrad"] <= 31. for k in ("wave", "ray"))
            or any(new["sample_pA"] < old["sample_pA"] for old, new in
                   zip(a["source"]["runs"], b["source"]["runs"], strict=True))):
        raise ValueError("Unmatched sources or failed Normal operating constraints")

    four = len(a["source"]["runs"]) == len(nw.FOUR_DUAL_SEEDS)
    if four:
        if not 0. < b["continuous"]["d95_nm"] <= a["continuous"]["d95_nm"] < np.inf:
            raise ValueError("Four-scramble Normal requires a non-increasing wave D95")
        if any(not 0. <= row["aberrations"].get("threefold_rms_nm", -1.) < np.inf for row in (a, b)):
            raise ValueError("Four-scramble Normal requires the measured threefold geometric residual")

    def metrics(row):
        w, c, ab = row["wave"], row["continuous"], row["aberrations"]
        orders = ab["order_rms_nm"]
        result = dict(sample_pA=w["sample_pA"], alpha95_mrad=w["alpha95_mrad"],
                    fwhm_pm=1000.*w["fwhm_nm"] if w.get("fwhm_nm") else None,
                    d50_pm=c["d50_nm"]*1000., d95_pm=c["d95_nm"]*1000.,
                    order5_to_9_pm=1000.*float(np.linalg.norm([orders[str(k)] for k in range(5, 10)])),
                    sixfold_pm=ab["sixfold_rms_nm"]*1000.,
                    peak_1nm_pA_nm2=w["tails"]["1.00"]["peak_pA_nm2"],
                    outside_05nm_pA=c["outer"]["0.50"]["current_pA"],
                    outside_1nm_pA=c["outer"]["1.00"]["current_pA"],
                    outside_2nm_pA=c["outer"]["2.00"]["current_pA"])
        if four:
            result["threefold_pm"] = 1000.*ab["threefold_rms_nm"]
        return result

    return dict(schema="dual-normal-comparison-v1", before=metrics(a), after=metrics(b))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Parent directory containing the seed directories")
    population = parser.add_mutually_exclusive_group()
    population.add_argument("--extended", action="store_true", help="Add seed 44879 to the original two scrambles")
    population.add_argument("--four", action="store_true", help="Use all four scrambles including 52798")
    parser.add_argument("relay", type=Path, help="Dual-gap configuration used in all traces")
    parser.add_argument("output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--before", type=Path, help="Wave report from matched baseline launches")
    mode.add_argument("--unrotated", action="store_true",
                      help="Original azimuths only, alternate grid and polynomial orders for sensitivity")
    args = parser.parse_args()
    limit_worker()
    result = solve(args.folder, args.relay, args.output, unrotated=args.unrotated,
                   extended=args.extended, four=args.four)
    if args.before:
        comparison = compare(load_profile(args.before), result)
        nw._save(args.output/"comparison.json", comparison)
        print(comparison)


if __name__ == "__main__":
    main()
