"""Paired full-bandwidth wave and geometric measurements for Nanoprobe Normal."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from temsim.fem.diffraction import _axes, _spot
from temsim.fem.large_angle_wave import _disk, _value, reconstruct
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.relay import reference, trial_currents
from temsim.fem.resources import limit_worker
from temsim.paths import bundled_root

if __package__:
    from .geometric_wave import _array_digest, _mean_map, _orders, _polar_fit
    from .normal_transport import _spot as geometric_spot
    from .objective_wave import _tails
    from .outer_audit import describe
else:
    from geometric_wave import _array_digest, _mean_map, _orders, _polar_fit
    from normal_transport import _spot as geometric_spot
    from objective_wave import _tails
    from outer_audit import describe

SEEDS = (67981, 86179, 62191)
DUAL_SEEDS = (29041, 36960)
EXTENDED_DUAL_SEEDS = (*DUAL_SEEDS, 44879)
FOUR_DUAL_SEEDS = (*EXTENDED_DUAL_SEEDS, 52798)
BASE_COUNT = 131072
AZIMUTHS = 16
MATCH = ("entrance", "energy_eV", "current_uA", "ray_ids", "parent_ids")
REFERENCE = bundled_root() / "docs/nanoprobe/data/relay_screen_trial.json"


def _sha(path):
    with path.open("rb") as f:
        h = sha256()
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
        return h.hexdigest()


def _save(path, data):
    with path.open("x", encoding="utf8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")


def sixfold(mapping):
    """RMS of signed angular modes ±6 of radial plus i tangential error."""
    disk, area = _disk()
    xy = _value(mapping[..., 2:], disk)
    theta = np.arctan2(disk[:, 1], disk[:, 0])
    ring = area.reshape(-1, 64).sum(axis=1)
    result = {}
    for m in (-6, 6):
        order = (xy[:, 0]+1j*xy[:, 1])*np.exp(-1j*(1+m)*theta)
        result[str(m)] = float(np.sqrt(ring @ abs(order.reshape(-1, 64).mean(axis=1))**2))
    return result


def geometry(rays):
    mapping, summary = _mean_map(rays)
    six = sixfold(mapping)
    polar = _polar_fit(mapping)
    # Preserve the projection's normalization while reporting its physical
    # coefficients and equivalent radial errors at the Normal angle.
    for fit in polar["fits"].values():
        for key, term in fit["terms"].items():
            term["radial_at_30_mrad_pm"] = 1000.*term["value_nm"]*.030**int(key[1])
    return dict(summary, **_orders(mapping), sixth_modes_rms_nm=six,
                sixfold_rms_nm=float(np.linalg.norm(list(six.values()))), polar=polar)


def harmonics(axis, image, center, *, divisions=1):
    """Sum annular Fourier magnitudes. Split pixels for a sampling check."""
    dx, dy = axis-center[0], axis-center[1]
    pitch = axis[1]-axis[0]
    z = dx[None, :]+1j*dy[:, None]
    n = int((abs(z).max()+pitch)/.025)+2
    totals = np.zeros((2, n), complex)
    offsets = ((np.arange(divisions)+.5)/divisions-.5)*pitch
    for u in offsets:
        for v in offsets:
            a = z+complex(u, v)
            r = abs(a)
            phase = (a/np.maximum(r, 1.e-30))**3
            k = np.floor(r/.025).astype(int).ravel()
            for row, direction in zip(totals, (phase, phase*phase)):
                values = (image*direction).ravel()
                row.real += np.bincount(k, values.real, minlength=n)
                row.imag += np.bincount(k, values.imag, minlength=n)
    return (abs(totals).sum(axis=1)/(divisions**2*image.sum())).tolist()


def _positions(report):
    count = report["relative_crossovers"]
    gun = report["gun_crossovers"]
    positions = [v for r in count["intervals"].values() for v in r["waist_z_mm"]]
    if (count["status"] != "PASS" or len(positions) != 4 or gun["status"] != "PASS"
            or gun["intervals"]["tip_to_gun_exit"]["median_crossings"] != 1
            or count["intervals"]["c2_to_c3"]["waist_z_mm"]):
        raise ValueError("The trace failed the Normal topology check")
    return positions


def _check_rays(rays, report):
    n = report["sample"]
    ids = rays["ray_ids"]
    current = rays["current_uA"]
    info = report["source_sampling"]
    rotations, base = info["azimuths"], info["base_c2_survivors"]
    if (ids.shape != (n,) or not n or n % 2 or np.any(np.diff(ids) <= 0)
            or ids[0] < 0 or ids[-1] >= report["emitted"]
            or rays["parent_ids"].shape != (n,) or rays["energy_eV"].shape != (n,)
            or not np.array_equal(current[::2], current[1::2])
            or n != base*rotations or ids[base-1] >= info["base_count"]
            or not np.array_equal(ids[::2] ^ 1, ids[1::2])
            or not np.array_equal(rays["parent_ids"][::2], rays["parent_ids"][1::2])
            or current.shape != (n,) or np.any(current <= 0.)
            or report["C2_transmitted"] != n
            or report["sample_nA"] != report["C2_transmitted_nA"]
            or not np.isclose(1.e3*current.sum(), report["sample_nA"], atol=0., rtol=1.e-12)
            or float(rays["entrance_z_m"]) != .860):
        raise ValueError("The clipped beam, aperture current or entrance IDs changed")
    for i in range(1, rotations):
        part = slice(base*i, base*(i+1))
        if (not np.array_equal(ids[part], ids[:base]+i*info["base_count"])
                or any(not np.array_equal(rays[k][part], rays[k][:base])
                       for k in ("energy_eV", "parent_ids", "current_uA"))):
            raise ValueError("Incomplete or reweighted entrance rotations")


def dual_seeds(*, extended=False, four=False):
    """Return the ordered launch blocks required for a paired B measurement."""
    if four and extended:
        raise ValueError("Select either three or four dual-gap scrambles")
    if four:
        return FOUR_DUAL_SEEDS
    return EXTENDED_DUAL_SEEDS if extended else DUAL_SEEDS


def pool(folder, relay, *, unrotated=False, dual_gap=False, extended=False, four=False):
    """All scrambles represent the full source, so average their incident currents."""
    if (extended or four) and not dual_gap:
        raise ValueError("The extended dual-gap validation requires a B insert")
    seeds = dual_seeds(extended=extended, four=four) if dual_gap else SEEDS
    profile = load_profile(default_fem_profile())
    if dual_gap:
        from temsim.fem.normal_default import check_dual_gap, dual_gap_drives
        settings = dual_gap_drives(profile, relay)
    else:
        settings = trial_currents(profile, load_profile(relay))
    chunks = {k: [] for k in (*MATCH, "end")}
    rows, runs = [], []
    size = BASE_COUNT*(1 if unrotated else AZIMUTHS)
    for j, seed in enumerate(seeds):
        directory = folder / str(seed)
        result = load_profile(directory/"result.json")
        plan = result["illumination"]
        source = result["source_sampling"]
        fields = plan["current_A"]
        if dual_gap:
            check_dual_gap(plan)
            if (fields != settings or plan["seed"] != seed or plan["count"] != BASE_COUNT*AZIMUTHS
                    or source["symmetry"]["azimuths"] != AZIMUTHS
                    or len(source["symmetry"]["direct_checks"]) != 3):
                raise ValueError("Dual-gap drives or sampling do not match the requested trace")
        elif (plan["geometry"] != "installed" or plan["split"] is not None
              or plan["lenses_A"]["C1"] != -10. or plan["lenses_A"]["C2"] != 0.):
            raise ValueError("Expected the installed Normal condenser")
        if (result["schema"] != "temsim-normal-transport-v1"
                or source["seed"] != seed or source["base_count"] != BASE_COUNT
                or source["azimuths"] != AZIMUTHS or source["count"] != BASE_COUNT*AZIMUTHS
                or result["emitted"] != source["count"] or result["relay_sha256"] != _sha(relay)
                or plan["reference"] != reference(profile) or plan["mode"] != "nano_probe"
                or plan["round_only"]
                or plan["c1_diameter_um"] != 1000. or plan["foil_diameter_um"] != 100.
                or fields != {k: settings.get(k, profile["current_A"].get(k, 0.)) for k in fields}
                or not settings.keys() <= fields.keys()
                or plan["field_sha256"] != result["field_sha256"]
                or result["landings_sha256"] != _sha(directory/"landings.npz")
                or result["paths_sha256"] != _sha(directory/"paths.npz")
                or plan != load_profile(directory/"proposal.json")):
            raise ValueError(f"Incompatible Normal beam for seed {seed}")
        with np.load(directory/"landings.npz", allow_pickle=False) as data:
            rays = dict(data)
        _check_rays(rays, result)
        if j == 0:
            bz, field_id = float(rays["axial_field_T"]), result["field_sha256"]
        if field_id != result["field_sha256"] or bz != float(rays["axial_field_T"]):
            raise ValueError("All scrambles must use one unchanged excitation")
        count = int(np.searchsorted(rays["ray_ids"], size))
        if count != source["base_c2_survivors"]*(1 if unrotated else AZIMUTHS):
            raise ValueError("Incomplete angular quadrature")
        for k in chunks:
            a = rays[k][:count].copy()
            if k == "current_uA":
                a *= (AZIMUTHS if unrotated else 1.)/len(seeds)
            if k == "ray_ids":
                a += size*j
            chunks[k].append(a)
        runs.append(dict(seed=seed, launches=size, sample=count,
                         base_gun_exit=source["base_gun_exit"], base_arrivals=source["base_c2_survivors"],
                         gun_cache_sha256=source["gun_cache_sha256"], sample_pA=result["sample_nA"]*1000.))
        rows.append(dict(seed=seed, waists_mm=_positions(result), landings_sha256=result["landings_sha256"],
                         result_sha256=_sha(directory/"result.json"), geometric_probe=result["geometric_probe"]))
    # Release the separate launch blocks before allocating geometric fit arrays.
    pooled = {k: np.concatenate(v) for k, v in chunks.items()}
    del chunks, rays, a
    pooled["axial_field_T"] = bz
    geom = geometric_spot(pooled["end"], pooled["current_uA"], pooled["parent_ids"])
    if not unrotated and geom["sample"] <= 2000000:
        raise ValueError("The main study requires over two million specimen arrivals")
    source = dict(runs=runs, count=len(seeds)*size, sample=geom["sample"], sample_pA=geom["sample_pA"],
                  base_count=len(seeds)*BASE_COUNT, azimuths=size//BASE_COUNT,
                  base_arrivals=sum(r["base_arrivals"] for r in runs),
                  distinct_parents=len(np.unique(pooled["parent_ids"])),
                  matched_sha256={key:_array_digest(pooled[key]) for key in MATCH})
    return pooled, dict(schema="fem-normal-wave-v1", source=source, ray=geom, validation=rows,
                        field_sha256=field_id, relay_sha256=_sha(relay),
                        landings_sha256=sha256("".join(r["landings_sha256"] for r in rows).encode()).hexdigest())


def measure(rays, *, pixels=1536, pitch=.004, bins=128, higher_order=False, subcells=4):
    """Use identical electron weights for the rays, each channel and the final intensity."""
    axis, _ = _axes(pixels, pitch)
    kwargs = dict(map_order=10, phase_order=14, chromatic_order=5) if higher_order else {}
    wave, image = reconstruct(rays, pixels=pixels, pitch_nm=pitch, energy_bins=bins, **kwargs)
    wave.update(schema="normal-mapped-pupil-v1")
    if (wave["modes"] != bins or wave["rays"] != len(rays["current_uA"])
            or not np.isclose(image.sum(), rays["current_uA"].sum(), rtol=1.e-10, atol=0.)):
        raise ValueError("Wave lost channels, arrivals or current")
    center = wave["centroid_xy_nm"]
    h3, h6 = harmonics(axis, image, center)
    if abs(h3-wave["third_harmonic_fraction"]) > 1.e-9:
        raise ValueError("Annular power harmonics disagree")
    u, v = harmonics(axis, image, center, divisions=subcells)
    wave.update(sixth_harmonic_fraction=h6, split_third_harmonic_fraction=u,
                split_sixth_harmonic_fraction=v, subdivisions=subcells,
                tails=_tails(axis, image, center), min_effective_rays_per_channel=min(
                    m["effective_rays"] for m in wave["mode_diagnostics"]))
    return wave, axis, image


def solve(root, side, *, alternate=False):
    folder = root/side
    output = root/(("check_" if alternate else "wave_")+side)
    if output.exists():
        raise FileExistsError(output)
    relay = root/"relay.json" if side == "after" else REFERENCE
    rays, row = pool(folder, relay, unrotated=alternate)
    return evaluate(output, rays, row, side, alternate=alternate)


def evaluate(output, rays, row, side, *, alternate=False, audit_modes=None):
    """Measure a verified population at its specified physical observation plane."""
    if output.exists():
        raise FileExistsError(output)
    print("Verified", side, row["ray"], flush=True)
    row["aberrations"] = geometry(rays)
    print("Mean-energy orders", row["aberrations"]["order_rms_nm"], flush=True)
    wave, axis, image = measure(rays, pixels=1280 if alternate else 1536,
                                pitch=.006 if alternate else .004, higher_order=alternate)
    if audit_modes is not None:
        audit_modes(rays, wave, 128)
    row["wave"] = wave
    print("Wave", side, wave["d50_nm"], wave["d95_nm"], wave["alpha95_mrad"], wave["warnings"], flush=True)
    output.mkdir(parents=True)
    path = output/"wave.npz"
    np.savez_compressed(path, x_nm=axis, intensity_uA=image, centroid_xy_nm=wave["centroid_xy_nm"],
                        modes=wave["modes"], field_sha256=row["field_sha256"],
                        landings_sha256=row["landings_sha256"])
    row["wave_sha256"] = _sha(path)
    row["continuous"] = describe(row, (axis, image, wave["centroid_xy_nm"]))
    _save(output/"report.json", row)
    return row


def paired(a, b):
    def groups(row):
        return [(r["mode_id"], r["energy_eV"], r["current_uA"]) for r in row["wave"]["mode_diagnostics"]]

    if (a["source"] != b["source"] or a["field_sha256"] == b["field_sha256"]
            or any(a["wave"][k] != b["wave"][k] for k in
                   ("modes", "pitch_nm", "pixels", "map_order", "phase_order", "chromatic_order"))
            or a["wave"]["modes"] != 128 or len(groups(a)) != 128 or groups(a) != groups(b)
            or not all(abs(b[k]["alpha95_mrad"]-30.) <= 1. for k in ("wave", "ray"))):
        raise ValueError("Expected matched Normal traces and a corrected semiangle within 30 ± 1 mrad")
    return dict(schema="normal-paired-wave-v1", before=a, after=b)


def compare(root, *, alternate=False):
    rows = []
    for side in ("before", "after"):
        path = root/(("check_" if alternate else "wave_")+side)
        row = load_profile(path/"report.json")
        if row["wave_sha256"] != _sha(path/"wave.npz"):
            raise ValueError("Modified intensity archive")
        with np.load(path/"wave.npz", allow_pickle=False) as data:
            metrics = _spot(data["x_nm"], data["intensity_uA"])
            if any(abs(row["wave"][k]-metrics[k]) > 1.e-10 for k in ("d50_nm", "d95_nm")):
                raise ValueError("Archived intensity diameters disagree")
        rows.append(row)
    result = paired(*rows)
    out = root/"analysis"
    out.mkdir(exist_ok=True)
    _save(out/("unrotated.json" if alternate else "comparison.json"), result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("side", choices=["before","after","compare"])
    parser.add_argument("--unrotated", action="store_true",
                        help="Independent grid and fit sensitivity check on original azimuths only")
    args = parser.parse_args()
    limit_worker()
    if args.side == "compare":
        compare(args.root, alternate=args.unrotated)
    else:
        solve(args.root, args.side, alternate=args.unrotated)
