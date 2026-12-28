"""Compare two complete, matched Large Angle illumination runs at the specimen."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import e, h

from temsim.fem.diffraction import _fit_phase, wavelength_nm
from temsim.fem.probe_aberrations import polar_terms
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.physics.beam_statistics import _weighted_quantile
from temsim.physics.fem_source_sampling import landing_metrics


def _radial_fit(alpha, energy_offset_eV, xy_nm, w):
    """Assess correlations with energy and radial position using the same incident rays."""
    sq = np.sum(alpha**2, axis=1)
    columns = np.stack([alpha, alpha*sq[:, None], alpha*energy_offset_eV[:, None]], axis=-1)
    columns -= np.einsum("n,nij->ij", w, columns)
    weighted = columns*np.sqrt(w[:, None, None])
    target = (xy_nm*np.sqrt(w[:, None])).ravel()
    fits = {}
    for n, label in ((2, "radial"), (3, "radial_and_energy")):
        c, _, rank, _ = np.linalg.lstsq(weighted[:, :, :n].reshape(-1, n), target, rcond=1.e-11)
        if rank != n:
            continue
        r = np.linalg.norm(xy_nm-columns[:, :, :n] @ c, axis=1)
        fits[label] = dict(linear_nm=float(c[0]), cubic_nm=float(c[1]),
                           linear_energy_slope_nm_per_eV=float(c[2]) if n == 3 else None,
                           residual_rms_nm=float(np.sqrt(w @ (r*r))),
                           residual_d95_nm=2*_weighted_quantile(r, w, .95))
    return dict(energy_sigma_eV=float(np.sqrt(w @ (energy_offset_eV**2))), fits=fits,
                scope="Residuals of fitted slope, cubic radial and energy-dependent slope terms. "
                      "Only diagnostic. Source correlations also affect the energy slope. "
                      "All geometric probe sizes are measured before subtracting any fit.")


def _phase_fit(rays, xy_nm, w):
    """Fit an effective phase gradient following the FEM pupil's local symmetric gauge."""
    end = rays["end"]
    slopes = end[:, 2:]
    energy = float(w @ rays["energy_eV"])
    bz = float(rays["axial_field_T"])
    alpha = slopes/np.sqrt(1. + np.sum(slopes**2, axis=1))[:, None]
    alpha -= .5e-9*e/h*bz*wavelength_nm(energy)*np.column_stack((-end[:, 1], end[:, 0]))
    alpha -= w @ alpha
    scale = float(np.linalg.norm(alpha, axis=1).max())
    rms = {}
    for degree in (2, 3, 4, 6):
        powers, coeff, _, diag = _fit_phase(alpha/scale, xy_nm, w, rays["ray_ids"], degree)
        rms[str(degree)] = diag["residual_rms_nm"]
    terms = polar_terms(powers, coeff, scale)
    fit = {}
    for (n, m), value in terms.items():
        if n:
            amplitude = float(abs(value) if m else value.real)
            fit[f"C{n}{m}"] = dict(value_nm=amplitude,
                                   azimuth_deg=float(np.degrees(np.angle(value))/m) if m else None,
                                   radial_edge_amplitude_nm=amplitude*scale**n)
    return dict(energy_eV=energy, axial_field_T=bz, max_canonical_radius=scale,
                residual_rms_nm_by_phase_degree=rms, terms=fit,
                radial_regression=_radial_fit(alpha, rays["energy_eV"]-energy, xy_nm, w),
                order6_fit_condition=diag["condition"], order6_holdout_rms_nm=diag["holdout_rms_nm"])


def _read(directory, profile, tolerance):
    trace, rays = trial_trace(directory, profile)
    plan = trace["illumination"]
    if (plan["mode"] != "nano_probe_large_angle" or plan["geometry"] != "installed"
            or plan.get("split") is not None or plan["round_only"]
            or trace["source_sha256"] != plan["reference"]["source_sha256"]
            or trace["emitted"] != plan["count"]):
        raise ValueError("Expected an installed Large Angle illumination trace")
    gun = trace["gun_crossovers"]
    column = trace["large_angle_crossovers"]
    intervals = column["intervals"]
    waists = [z for row in intervals.values() for z in row["waist_z_mm"]]
    if (gun["status"] != "PASS" or gun["intervals"]["tip_to_gun_exit"]["median_crossings"] != 1
            or column["status"] != "PASS" or len(waists) != 5
            or any(row["status"] != "PASS" or len(row["waist_z_mm"]) != row["expected_count"]
                   for row in intervals.values())):
        raise ValueError("Require one gun crossing and five resolved Large Angle crossovers")
    ids = rays["ray_ids"]
    if (ids.shape != (trace["sample"],) or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
            or np.min(ids) < 0 or np.max(ids) >= trace["emitted"]):
        raise ValueError("Invalid specimen ray identities")

    end, current = rays["end"], rays["current_uA"]
    probe = landing_metrics(end, current, rays["parent_ids"])
    for key in ("sample", "sample_pA", "rms_radius_nm", "d95_nm", "alpha95_mrad"):
        if not np.isclose(probe[key], trace["geometric_probe"][key], rtol=1.e-9, atol=1.e-12):
            raise ValueError(f"The measured {key} differs from the recorded value")
    if abs(probe["alpha95_mrad"] - 35.) > tolerance:
        raise ValueError("Measured convergence semiangle outside the requested band")
    w = current/current.sum()
    xy = (end[:, :2] - w @ end[:, :2])*1.e9
    r = np.linalg.norm(xy, axis=1)
    theta = np.arctan(np.linalg.norm(end[:, 2:] - w @ end[:, 2:], axis=1))*1.e3
    probe["d50_nm"] = 2*_weighted_quantile(r, w, .5)
    probe["d99_nm"] = 2*_weighted_quantile(r, w, .99)
    outer = theta > 38.
    probe["above_38_mrad"] = dict(
        current_fraction=float(w[outer].sum()),
        second_moment_nm2=float(w[outer] @ (r[outer]**2)),
    )
    details = dict(field_sha256=trace["field_sha256"], landings_sha256=trace["landings_sha256"],
                   geometric_probe=probe, waists_mm=waists, current_A=plan["current_A"],
                   phase_fit=_phase_fit(rays, xy, w))
    stop = trace.get("fixed_current_validation", {}).get("c1_stop", {})
    origin = dict(source_sampling=trace["source_sampling"], reference=plan["reference"],
                  count=plan["count"], seed=plan["seed"], foil_diameter_um=plan["foil_diameter_um"],
                  c1_diameter_um=plan.get("c1_diameter_um", profile["c1_aperture_um"]),
                  stops_sha256=stop.get("stops_sha256"), launches_sha256=stop.get("source_launches_sha256"),
                  gun_exit=trace["gun_exit"], c2_transmitted=trace["C2_transmitted"],
                  specimen_mm=trace["sample_z_mm"])
    order = np.argsort(ids)
    identity = {k: rays[k][order] for k in ("ray_ids", "parent_ids", "current_uA")}
    return origin, identity, details, (xy, r, theta, w)


def compare(before, after, *, tolerance=1.):
    if not np.isfinite(tolerance) or tolerance <= 0.:
        raise ValueError("Supply a positive angle tolerance in mrad")
    profile = load_profile(default_fem_profile())
    source, identity, a, first = _read(before, profile, tolerance)
    other, observed, b, second = _read(after, profile, tolerance)
    if source != other or any(not np.array_equal(observed[k], identity[k]) for k in identity):
        raise ValueError("Source, aperture, launch sample or transmitted identities and currents changed")
    factors = {k: a["geometric_probe"][k]/b["geometric_probe"][k]
               for k in ("d50_nm", "d95_nm", "rms_radius_nm")}
    report = dict(schema="installed-large-angle-comparison-v1", source=source,
                  alpha95_band_mrad=[35.-tolerance, 35.+tolerance],
                  measurement="Geometric specimen-plane diameters about the current centroid. "
                              "Both runs use the same incident sample, aperture, surviving ray IDs, "
                              "parent IDs and absolute ray currents. One gun crossing and five column waists.",
                  phase_convention="Current-weighted gradient fit to all landing positions. "
                                   "Single mean energy, local Bz symmetric gauge, centered canonical pupil. "
                                   "W = sum Cnm rho^(n+1) cos(m(phi-azimuth))/(n+1) in nm. "
                                   "Signed m=0 coefficients. The radial edge terms can cancel. "
                                   "Effective full-column terms include the energy spread and source size.",
                  before=a, after=b, before_over_after=factors)
    return report, (first, second)


def plot(report, data, path, *, common_scale=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle

    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8.3), height_ratios=[1.35, 1.], layout="constrained")
    fig.suptitle("Large Angle    /    Geometric probe at the specimen", fontsize=16, weight="bold")
    colours = ("#9a4428", "#007065")
    percent, radial = axes[1]
    limit_mrad = max(40., 2.*np.ceil(max(theta.max() for _, _, theta, _ in data)/2.))
    bins = np.arange(0., limit_mrad+1., 2.)
    maps = []
    limits = [1.1*max(abs(xy).max(), _weighted_quantile(r, w, .95)) for xy, r, _, w in data]
    if common_scale:
        limits = [max(limits)]*2
    for (xy, r, theta, w), limit in zip(data, limits):
        edges = np.linspace(-limit, limit, 101)
        image, _, _ = np.histogram2d(*xy.T, bins=(edges, edges), weights=w*100.)
        maps.append((image.T, limit))
    norm = LogNorm(min(im[im > 0].min() for im, _ in maps), max(im.max() for im, _ in maps))
    for i, (label, colour) in enumerate(zip(("Before", "After"), colours)):
        xy, r, theta, w = data[i]
        probe = report[label.lower()]["geometric_probe"]
        d95 = probe["d95_nm"]
        ax = axes[0, i]
        image, lim = maps[i]
        heat = ax.imshow(np.ma.masked_equal(image, 0.), origin="lower", norm=norm, cmap="inferno",
                         extent=(-lim, lim, -lim, lim), interpolation="nearest")
        ax.set_facecolor("#10111b")
        ax.add_patch(Circle((0., 0.), d95/2, color="#84e6f7", ls="--", fill=False, lw=1.2))
        ax.set(xlabel="x from centroid (nm)", ylabel="y from centroid (nm)")
        ax.set_title(f"{label}    D95 {d95:.4g} nm    α95 {probe['alpha95_mrad']:.2f} mrad", color=colour)
        order = np.argsort(r)
        percent.step(r[order], 100.*np.cumsum(w[order]), where="post", color=colour, label=label)
        percent.scatter(d95/2, 95., s=24, color=colour, zorder=4)
        mass = np.histogram(theta, bins, weights=w)[0]
        moments = np.histogram(theta, bins, weights=w*r**2)[0]
        rms = np.sqrt(np.divide(moments, mass, out=np.full_like(mass, np.nan), where=mass > 0.))
        radial.plot((bins[1:]+bins[:-1])/2, rms, "o-", ms=3.5, color=colour, label=label)
    scales = "Common spatial scale" if common_scale else "Separate spatial scales"
    fig.colorbar(heat, ax=axes[0, :], shrink=.88, label=f"Current per bin (%)   ·   {scales}")
    percent.axhline(95., color="#8b94a3", ls="--", lw=.8)
    percent.set(xscale="log", xlabel="Radius (nm)", ylabel="Enclosed current (%)", ylim=(0, 103))
    radial.set(yscale="log", xlabel="Mechanical semiangle (mrad)", ylabel="RMS radius (nm)", xlim=(0, limit_mrad))
    for ax in axes[1]:
        ax.grid(alpha=.2)
        ax.spines[["right", "top"]].set_visible(False)
        ax.legend(frameon=False, fontsize=9)
    fig.savefig(path, dpi=165)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path, help="New comparison directory")
    parser.add_argument("--angle-tolerance-mrad", type=float, default=1.)
    parser.add_argument("--common-scale", action="store_true", help="Use identical spatial bins in both maps")
    args = parser.parse_args()
    report, data = compare(args.before, args.after, tolerance=args.angle_tolerance_mrad)
    args.output.mkdir(parents=True, exist_ok=False)
    plot(report, data, args.output / "comparison.png", common_scale=args.common_scale)
    (args.output / "comparison.json").write_text(json.dumps(report, allow_nan=False, indent=2)+"\n",
                                                  encoding="utf-8")
    print("Before / after", report["before_over_after"])


if __name__ == "__main__":
    main()
