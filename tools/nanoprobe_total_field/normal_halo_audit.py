"""Audit matched 100k Normal traces and their saved 128-channel wave intensities.

Compare installed relay excitations at the same specimen plane, without tracing,
reweighting, energy selection, refocusing or fitting a chromatic correction.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from temsim.fem import relay
from temsim.fem.illumination import read_lenses
from temsim.fem.large_angle_wave import _basis, _disk, _powers, _value
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.paths import bundled_root
from temsim.physics.fem_source_sampling import angular_budgets

if __package__:
    from . import normal_default_wave as replay, normal_wave as nw
    from .sixfold_polar import integrate
    from .sixfold_validation import refine_peak
else:
    import normal_default_wave as replay
    import normal_wave as nw
    from sixfold_polar import integrate
    from sixfold_validation import refine_peak


BASELINE = bundled_root() / "docs/nanoprobe/data/normal_sixfold"
SAMPLING = dict(method="angular_quadrature", runs=[
    dict(emitted=n, seed=1249+i) for i, n in enumerate(angular_budgets(100_000))])
GRID = dict(schema="normal-mapped-pupil-v1", modes=128, pixels=1536, pitch_nm=.004,
            map_order=9, phase_order=12, chromatic_order=3, smoothing_scale=1.,
            include_residuals=True, folded=False)


def _trace(directory):
    """Validate either installed setting independently of the current GUI default."""
    profile = load_profile(default_fem_profile())
    plan = load_profile(directory/"proposal.json")
    report = load_profile(directory/"result.json")
    reference = relay.reference(profile)
    fixed = {k: profile["current_A"][k] for k in
             ("condenser_lens_1/physical-pack-0", "condenser_lens_2/physical-pack-1")}
    updates = {k: v for k, v in plan["current_A"].items() if k not in fixed}
    currents = fixed | relay.trial_currents(profile, dict(
        schema=relay.SCHEMA, normal_geometry=relay.NORMAL_GEOMETRY,
        reference=reference, current_A=updates))
    required = dict(schema="fem-illumination-v1", mode="nano_probe", geometry="installed",
                    count=100_000, seed=1249, foil_diameter_um=100., reference=reference,
                    split=None, focus_calibration=None, pencil=None, round_only=False,
                    current_A=currents, lenses_A=read_lenses(currents))
    if (any(plan.get(k) != v for k, v in required.items()) or report["illumination"] != plan
            or not plan["field_sha256"] or plan["field_sha256"] != report["field_sha256"]
            or any(report[k] != v for k, v in reference.items() if k != "basis_sha256")
            or report["emitted"] != 100_000 or report["source_sampling"] != SAMPLING
            or not np.isclose(report["emitted_nA"], 1000.*profile["source_current_uA"], rtol=1.e-12)):
        raise ValueError("Require the installed 100 um Normal column and matched 100k emission")
    positions = nw._positions(report)
    path = directory/"landings.npz"
    if report["landings_sha256"] != nw._sha(path):
        raise ValueError("Modified landing archive")
    with np.load(path, allow_pickle=False) as archive:
        rays = dict(archive)
    ray = replay._check_arrivals(rays, report)
    n = report["sample"]
    ids = rays["ray_ids"]
    if (not 0 < n == report["C2_transmitted"] <= report["gun_exit"] <= report["emitted"]
            or ids.dtype.kind not in "iu" or ids[0] < 0 or ids[-1] >= report["emitted"]
            or np.any(rays["parent_ids"] >= profile["source_count"]//2)
            or not np.all(rays["current_uA"] > 0.)
            or report["C2_transmitted_nA"] != report["sample_nA"]
            or not np.isclose(ray["sample_pA"], 1000.*report["sample_nA"], atol=0., rtol=1.e-12)
            or not 29. <= ray["alpha95_mrad"] <= 31.):
        raise ValueError("Invalid Normal IDs, current, transmission or semiangle")
    match = {k: report[k] for k in ("source_sha256", "source_sampling", "emitted", "emitted_nA",
                                     "gun_exit", "gun_exit_nA", "C2_transmitted", "C2_transmitted_nA",
                                     "sample", "sample_nA", "sample_z_mm")}
    match.update(foil_diameter_um=plan["foil_diameter_um"], reference=reference,
                 entrance_z_m=float(rays["entrance_z_m"]),
                 matched_arrays_sha256={k: nw._array_digest(rays[k]) for k in nw.MATCH})
    return dict(field_sha256=report["field_sha256"], landings_sha256=report["landings_sha256"],
                crossovers_mm=positions, ray=ray), match, rays


def _degree_modes(mapping):
    """Project the orthogonal degrees used in _orders onto signed polar harmonics.

    A Cartesian displacement expressed in the local radial/tangential frame
    acquires an extra exp(-i theta). Keep both signs since the field is complex.
    """
    disk, area = _disk()
    powers = _powers(9)
    weight = np.sqrt(area[:, None])
    q, _ = np.linalg.qr(weight*_basis(disk, powers))
    components = q.T @ (weight*_value(mapping[..., 2:], disk))
    degree = np.sum(powers, axis=1)
    theta = np.arctan2(disk[:, 1], disk[:, 0])
    rings = area.reshape(-1, 64).sum(axis=1)
    modes = {}
    for n in range(2, 10):
        select = degree == n
        xy = (q[:, select] @ components[select])/weight
        z = (xy[:, 0]+1j*xy[:, 1])*np.exp(-1j*theta)
        row = {}
        for m in (-3, 3, -6, 6):
            value = (z*np.exp(-1j*m*theta)).reshape(-1, 64).mean(axis=1)
            row[str(m)] = float(np.sqrt(rings @ abs(value)**2))
        modes[str(n)] = row
    return modes


def _geometry(rays):
    mapping, summary = nw._mean_map(rays)
    modes = _degree_modes(mapping)
    six = nw.sixfold(mapping)
    summary.update(nw._orders(mapping), sixth_modes_rms_nm=six, degree_modes_rms_nm=modes,
                   sixfold_rms_nm=float(np.linalg.norm(list(six.values()))))
    for k, v in (summary["third_modes_rms_nm"] | six).items():
        if not np.isclose(np.linalg.norm([row[k] for row in modes.values()]), v, atol=1.e-12, rtol=1.e-9):
            raise ArithmeticError("Angular harmonics do not recover the full map amplitude")
    # Effective scalar-gradient coefficients are not orthogonal RMS errors.
    terms = nw._polar_fit(mapping)["fits"]["9"]["terms"]
    summary["polar_order9"] = {
        name: dict(value_nm=t["value_nm"], azimuth_deg=t["azimuth_deg"],
                   radial_at_30_mrad_pm=1000.*t["value_nm"]*.030**int(name[1]))
        for name, t in terms.items() if int(name[1]) >= 5 or name[2:] in ("3", "6")}
    return summary


def _peaks(folder):
    """Keep the full set of cuts even when their maxima change in opposite directions."""
    peaks = {f"{cut:.2f}": refine_peak(folder, threshold=cut) for cut in (.5, .75, 1., 1.25, 1.5, 2.)}
    return dict(outer_peaks=peaks, peak_outside_1nm=peaks["1.00"])


def _wave(folder, trace, match, rays):
    report = load_profile(folder/"report.json")
    path = folder/"wave.npz"
    wave = report["wave"]
    source = dict(count=match["emitted"], sample=match["sample"], sampling=match["source_sampling"],
                  distinct_parents=int(np.unique(rays["parent_ids"]).size), source_sha256=match["source_sha256"])
    if (report["schema"] != "normal-default-wave-v1" or report["source"] != source
            or report["specimen_z_mm"] != match["sample_z_mm"] or report["entrance_z_m"] != match["entrance_z_m"]
            or any(report[k] != trace[k] for k in ("field_sha256", "landings_sha256"))
            or report["wave_sha256"] != nw._sha(path)
            or any(wave[k] != v for k, v in GRID.items()) or wave.get("phase_spread", False)
            or wave["rays"] != match["sample"]
            or not 29. <= wave["alpha95_mrad"] <= 31.
            or wave["axial_field_T"] != float(rays["axial_field_T"])):
        raise ValueError("Require the matching Normal 128-channel archive at the physical specimen")
    replay._audit_modes(rays, wave, 128)
    with np.load(path, allow_pickle=False) as data:
        x, image, center = data["x_nm"], data["intensity_uA"], data["centroid_xy_nm"]
        if (len(x) != GRID["pixels"] or image.shape != (len(x), len(x))
                or not np.isclose(x[1]-x[0], GRID["pitch_nm"], atol=1.e-12, rtol=0.)
                or any(str(data[k]) != trace[k] for k in ("field_sha256", "landings_sha256"))
                or int(data["modes"]) != 128 or image.min() < 0. or not np.isfinite(image).all()
                or not np.allclose([image.sum()*1.e6, wave["sample_pA"]], trace["ray"]["sample_pA"],
                                   atol=0., rtol=1.e-10)):
            raise ValueError("Wave archive has different sampling, ray identities or current")
    spot = nw._spot(x, image)
    h3, h6 = nw.harmonics(x, image, center)
    if (not np.allclose(center, spot["centroid_xy_nm"], rtol=0., atol=1.e-12)
            or any(abs(spot[k]-wave[k]) > 1.e-10 for k in ("d50_nm", "d95_nm"))
            or abs(h3-wave["third_harmonic_fraction"]) > 1.e-9
            or abs(h6-wave["sixth_harmonic_fraction"]) > 1.e-9):
        raise ValueError("Recomputed wave metrics disagree with the archive")
    continuous = nw.describe(dict(report, source=trace["ray"]), (x, image, center))
    outer = continuous.pop("outer")
    polar = integrate(x, image, center, higher=True)
    if abs(polar["outside_1nm"]["power_fraction"]-outer["1.00"]["fraction"]) > 1.e-6:
        raise ArithmeticError("Polar quadrature and Fourier disk integration disagree at 1 nm")
    return dict(spot, sample_pA=wave["sample_pA"], alpha95_mrad=wave["alpha95_mrad"],
                wave_sha256=continuous.pop("wave_sha256"), landings_sha256=continuous.pop("landings_sha256"),
                continuous=continuous, outer=outer, **_peaks(folder),
                polar=polar, modes=wave["modes"],
                warnings=wave["warnings"], groups_under_100_effective_rays=wave["groups_under_100_effective_rays"])


def _changes(before, after):
    """Signed differences in original units. Angles are periodic and excluded."""
    result = {}
    for key, value in before.items():
        if isinstance(value, dict):
            result[key] = _changes(value, after[key])
        elif isinstance(value, (float, np.floating)) and not key.endswith("_deg"):
            result[key] = after[key]-value
    return result


def audit(before, before_wave, after, after_wave):
    first, match, old = _trace(before)
    last, other, new = _trace(after)
    if match != other:
        changed = [key for key in match if match[key] != other[key]]
        raise ValueError(f"Unpaired Normal beam: {changed}")
    for trace, folder, rays in ((first, before_wave, old), (last, after_wave, new)):
        trace.update(geometry=_geometry(rays), wave=_wave(folder, trace, match, rays))
    return dict(schema="normal-halo-audit-v1", matching=match, wave_settings=GRID,
                scope="After minus before. Ray and split-pixel wave diameters at the specimen. "
                      "Continuous diameters and outer currents use Fourier disk integration about "
                      "the current centroid within the saved field. Polar quadrature measures H3/H6/H9/H12 "
                      "using 25 pm annuli and total image current as denominator, including outside 1 nm. "
                      "Mean-energy geometric orders are orthogonal RMS displacements over a uniform disk.",
                before=first, after=last, changes=_changes(first, last))


def independent(before, after):
    """Pair the three additional source scrambles without mixing them into the default."""
    rows, results = [], []
    for folder in (before, after):
        report = load_profile(folder/"report.json")
        source = report["source"]
        path = folder/"wave.npz"
        if (report["relay_sha256"] != nw._sha(folder.parent/"relay.json")
                or report["wave_sha256"] != nw._sha(path)
                or source["sample"] <= 2_000_000 or source["azimuths"] != 16
                or source["count"] != 3*131072*16
                or [v["seed"] for v in source["runs"]] != [67981, 86179, 62191]
                or any(len(v["waists_mm"]) != 4 for v in report["validation"])):
            raise ValueError("Expected the verified three-scramble wave and four column crossovers")
        for run, validation in zip(source["runs"], report["validation"], strict=True):
            directory = folder.parent/"after"/str(run["seed"])
            result = load_profile(directory/"result.json")
            if (validation["seed"] != run["seed"] or validation["waists_mm"] != nw._positions(result)
                    or validation["result_sha256"] != nw._sha(directory/"result.json")
                    or validation["landings_sha256"] != nw._sha(directory/"landings.npz")
                    or result["paths_sha256"] != nw._sha(directory/"paths.npz")
                    or result["field_sha256"] != report["field_sha256"]
                    or result["sample"] != run["sample"] or result["sample"] != result["C2_transmitted"]):
                raise ValueError("The source scramble and wave archive disagree")
        with np.load(path, allow_pickle=False) as arrays:
            x, im, center = (arrays[k] for k in ("x_nm", "intensity_uA", "centroid_xy_nm"))
            if (any(str(arrays[k]) != report[k] for k in ("field_sha256", "landings_sha256"))
                    or int(arrays["modes"]) != 128 or not np.isfinite(im).all() or im.min() < 0.
                    or not np.isclose(im.sum()*1.e6, source["sample_pA"], rtol=1.e-10, atol=0.)):
                raise ValueError("Inconsistent independent wave or current")
        spot = nw._spot(x, im)
        if any(abs(spot[k]-report["wave"][k]) > 1.e-10 for k in ("d50_nm", "d95_nm")):
            raise ValueError("Independent diameters disagree")
        summary = nw.describe(report, (x, im, center))
        results.append(dict(
            field_sha256=report["field_sha256"], wave_sha256=report["wave_sha256"],
            wave={k:report["wave"][k] for k in ("d50_nm", "d95_nm", "alpha95_mrad", "fwhm_nm")},
            geometry={k: report["aberrations"][k] for k in
                      ("order_rms_nm", "high_order_rms_nm", "threefold_rms_nm", "sixfold_rms_nm")},
            outer=summary["outer"], **_peaks(folder)))
        rows.append(report)
    nw.paired(*rows)
    return dict(schema="normal-halo-independent-v1", source=rows[0]["source"],
                scope="Three additional scrambles with 16 correlated azimuths per base ray. "
                      "Absolute current is averaged across scrambles.",
                before=results[0], after=results[1], changes=_changes(*results))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--before", type=Path, default=BASELINE/"default_100k")
    parser.add_argument("--before-wave", type=Path, default=BASELINE/"check_100k/wave128")
    parser.add_argument("--after", type=Path)
    parser.add_argument("--after-wave", type=Path, required=True)
    parser.add_argument("--independent", action="store_true", help="Compare 3 × 131072 × 16 launches")
    args = parser.parse_args(argv)
    if args.output.exists():
        raise FileExistsError(args.output)
    nw.limit_worker()
    if args.independent:
        result = independent(BASELINE/"wave_after", args.after_wave)
    elif args.after is None:
        parser.error("The 100k comparison needs --after pointing to the new illumination")
    else:
        result = audit(args.before, args.before_wave, args.after, args.after_wave)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    nw._save(args.output, result)


if __name__ == "__main__":
    main()
