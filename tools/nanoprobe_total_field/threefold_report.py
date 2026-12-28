"""Compare two Large Angle FEM runs on one launch sample at the physical specimen."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from temsim.fem.large_angle_wave import halo_metrics, reconstruct
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.symmetry import trial_fields
from temsim.fem.threefold import ThreefoldMerit
from temsim.physics.fem_source_sampling import landing_metrics

if __package__:
    from .large_angle_report import _read
else:
    from large_angle_report import _read


def _image(directory, trace):
    path = directory / "wave_probe.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != trace["wave_sha256"]:
        raise ValueError("Wave intensity has changed")
    with np.load(path, allow_pickle=False) as data:
        x, intensity = data["x_nm"], data["intensity_uA"]
        if str(data["landings_sha256"]) != trace["landings_sha256"]:
            raise ValueError("Wave map was reconstructed from a different landing population")
    if (intensity.shape != (len(x), len(x)) or np.min(intensity) < 0. or not np.isfinite(intensity).all()
            or not np.isclose(intensity.sum()*1.e6, trace["geometric_probe"]["sample_pA"], rtol=1.e-9, atol=0.)):
        raise ValueError("Invalid propagated intensity or current mismatch")
    return x, intensity


def _summarize(trace, detail, x, intensity):
    metrics = trace["wave_probe"]
    wave = {key: metrics[key] for key in (
        "d50_nm", "d95_nm", "alpha95_mrad", "fwhm_nm", "sample_pA", "pixels", "pitch_nm",
        "modes", "energy_sigma_eV", "phase_residual_rms_nm", "residual_rms_nm",
        "min_jacobian", "max_phase_step_rad", "boundary_fraction", "warnings")}
    wave.update(halo_metrics(x, intensity, metrics["centroid_xy_nm"]))
    return dict(field_sha256=trace["field_sha256"], c2_um=trace["illumination"]["foil_diameter_um"],
                waists_mm=detail["waists_mm"], geometric=detail["geometric_probe"],
                wave=wave, aberrations=trace["threefold_diagnostics"])


def _flux_balance(reports, records, left, right):
    """Compare absolute arrival currents after cancelling the verified common launches."""
    if not reports[1]["c2_um"] >= reports[0]["c2_um"] >= 2.85:
        raise ValueError("C2 aperture must retain at least the previous clear diameter")
    exclusive = []
    for report, record, common in zip(reports, records, (left, right)):
        current = record["current_uA"]
        only = np.ones(len(current), dtype=bool)
        only[common] = False
        exclusive.append(current[only])
        if not np.isclose(report["wave"]["sample_pA"], math.fsum(current)*1.e6, rtol=1.e-9, atol=0.):
            raise ValueError("Wave current must match the absolute current of specimen arrivals")
        if not abs(report["wave"]["alpha95_mrad"]-35.) <= 1.:
            raise ValueError("Wave convergence semiangle outside the requested band")
    lost, gained = exclusive
    # Sum the signed changes directly so a very small loss cannot be hidden
    # by rounding two much larger totals or by a higher number of arrivals.
    delta = math.fsum(np.r_[gained, -lost])*1.e6
    if delta < 0.:
        raise ValueError(f"Specimen current decreased by {-delta:.9g} pA on the matched launches")
    before, after = [math.fsum(r["current_uA"])*1.e6 for r in records]
    return dict(before_pA=before, after_pA=after, shared_pA=math.fsum(records[0]["current_uA"][left])*1.e6,
                lost_arrivals=len(lost), gained_arrivals=len(gained), identical_arrivals=not (len(lost) or len(gained)),
                lost_pA=math.fsum(lost)*1.e6, gained_pA=math.fsum(gained)*1.e6, delta_pA=delta,
                change_fraction=delta/before, exposure_factor=before/after)


def _common_metrics(summary, record, selected):
    """Reuse each full reconstruction when all its arrivals belong to the intersection."""
    if len(selected) == len(record["ray_ids"]):
        summary["common_arrivals"] = summary["geometric"].copy()
        summary["common_aberrations"] = summary["aberrations"].copy()
        check = summary["wave"]
    else:
        summary["common_arrivals"] = landing_metrics(record["end"][selected], record["current_uA"][selected],
                                                      record["parent_ids"][selected])
        common_rays = {key: record[key][selected] for key in ("end", "entrance", "current_uA", "energy_eV")}
        common_rays["axial_field_T"] = record["axial_field_T"]
        merit = ThreefoldMerit(common_rays["entrance"], common_rays["energy_eV"], common_rays["current_uA"])
        summary["common_aberrations"] = merit.measure(common_rays["end"])
        check = reconstruct(common_rays)[0]
    summary["common_wave"] = {key: check[key] for key in (
        "d50_nm", "d95_nm", "alpha95_mrad", "sample_pA", "phase_residual_rms_nm", "warnings",
        "third_harmonic_fraction", "outside_05_fraction", "outside_10_fraction", "outside_05_peak_ratio")}


def compare(before, after):
    profile = load_profile(default_fem_profile())
    origins, reports, maps, records = [], [], [], []
    for directory in (before, after):
        source, _, detail, _ = _read(directory, profile, tolerance=1.)
        trace, rays = trial_trace(directory, profile)
        trial_fields(profile, trace["illumination"])
        x, intensity = _image(directory, trace)
        origins.append(source)
        maps.append((x, intensity, trace["wave_probe"]["centroid_xy_nm"]))
        records.append(rays)
        reports.append(_summarize(trace, detail, x, intensity))
        if "fixed_exit_cc" in trace:
            pencil = trace["fixed_exit_cc"]
            if pencil["field_sha256"] != trace["field_sha256"]:
                raise ValueError("Fixed-exit Cc was measured on a different field")
            reports[-1]["cc_mm"] = pencil["cc_mm"]
    common = ("reference", "source_sampling", "count", "seed", "c1_diameter_um", "gun_exit",
              "launches_sha256", "stops_sha256", "specimen_mm")
    if (not origins[0]["launches_sha256"] or not origins[0]["stops_sha256"]
            or any(origins[0][key] != origins[1][key] for key in common)
            or not np.array_equal(maps[0][0], maps[1][0])):
        raise ValueError("Compare the same emission, gun stops, specimen and wave grid")
    cc = "cc_correction" in trace["illumination"]
    fit = trace["illumination"]["cc_correction" if cc else "threefold_correction"]
    if (fit["baseline_field_sha256"] != reports[0]["field_sha256"]
            or fit["training_seed"] == origins[1]["seed"]):
        raise ValueError("Use the specified baseline and a launch scramble outside training")
    shared, left, right = np.intersect1d(records[0]["ray_ids"], records[1]["ray_ids"], return_indices=True)
    if (not len(shared) or any(not np.array_equal(records[0][key][left], records[1][key][right])
                               for key in ("current_uA", "energy_eV", "parent_ids"))):
        raise ValueError("The common launch identities or weights do not match")
    schema = "large-angle-cc-wave-check-v1" if cc else "large-angle-threefold-wave-check-v1"
    report = dict(schema=schema, source={k: origins[0][k] for k in common},
                  before=reports[0], after=reports[1], common_arrivals=len(shared),
                  scope="Both full populations include every arrival at the physical specimen. The common "
                        "wave and ray comparison uses only the intersection of launch IDs.")
    if cc and fit.get("preserve_current") is True:
        if any("cc_mm" not in item for item in reports):
            raise ValueError("Both current-matched replays require a fixed-exit Cc measurement")
        report.update(schema="large-angle-flux-wave-check-v1", flux=_flux_balance(reports, records, left, right))
    for summary, record, selected in zip(reports, records, (left, right)):
        _common_metrics(summary, record, selected)
    return report, maps


def sensitivity(directory):
    """Change one reconstruction choice at a time without changing any ray."""
    trace, rays = trial_trace(directory, load_profile(default_fem_profile()))
    rows = []
    for settings in (None, dict(pixels=1280), dict(pixels=768, pitch_nm=.008), dict(energy_bins=4),
                     dict(energy_bins=10), dict(energy_bins=16), dict(map_order=10), dict(phase_order=14),
                     dict(smoothing_scale=.6)):
        metrics = trace["wave_probe"] if settings is None else reconstruct(rays, **settings)[0]
        row = {key: metrics[key] for key in (
            "pixels", "pitch_nm", "modes", "map_order", "phase_order", "smoothing_scale",
            "d50_nm", "d95_nm", "alpha95_mrad", "fwhm_nm", "boundary_fraction",
            "sample_pA", "max_phase_step_rad", "phase_residual_rms_nm", "warnings")}
        for key in ("third_harmonic_fraction", "outside_05_fraction", "outside_05_peak_ratio"):
            if key in metrics:
                row[key] = metrics[key]
        rows.append(row)
        print("Wave check", settings, rows[-1]["d50_nm"], rows[-1]["d95_nm"], flush=True)
    return rows


def draw(report, maps, output):
    """Use one scale for both probe densities and plot all transmitted current."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle
    from matplotlib.ticker import PercentFormatter

    ink = "#142d46"
    colors = ["#8a5069", "#007d80"]
    flux = report["schema"] == "large-angle-flux-wave-check-v1"
    cc = flux or report["schema"] == "large-angle-cc-wave-check-v1"
    if flux:
        titles = ["Previous Cc fit", "Current-preserving fit"]
    elif cc:
        titles = ["Previous threefold fit", "Cc and sidelobe fit"]
    else:
        titles = ["Previous higher-order fit", "Threefold and energy fit"]
    plt.rcParams.update({"font.size": 10, "font.family": "DejaVu Sans", "axes.edgecolor": "#b6c5cd",
                         "axes.labelcolor": ink, "xtick.color": ink, "ytick.color": ink, "text.color": ink})
    fig = plt.figure(figsize=(11.4, 9.6), facecolor="#fbfcfd")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.95, 1.], width_ratios=[1., 1., .045],
                            wspace=.19, hspace=.39, left=.089, right=.922, top=.845, bottom=.083)
    fig.text(.083, .948, "Large Angle   /   Probe at the specimen", fontsize=20, fontweight="bold")
    fig.text(.084, .907, f"{report['source']['count']:,} matched launches    ·    "
             f"{report['after']['wave']['modes']} energy channels    ·    5 column crossovers    ·    "
             "Solid circle D50, dashed circle D95", fontsize=11)
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    if cc:
        lower = grid[1, :2].subgridspec(1, 2, wspace=.32)
        curve, envelope = [fig.add_subplot(cell) for cell in lower]
    else:
        curve = fig.add_subplot(grid[1, :2])
    norm = LogNorm(.003, 100. if cc else 30.)
    for i, (ax, side, data) in enumerate(zip(axes, ("before", "after"), maps)):
        x, image, (cx, cy) = data
        step = x[1]-x[0]
        w = report[side]["wave"]
        extent = np.tile([x[0]-.5*step, x[-1]+.5*step], 2) - np.repeat([cx, cy], 2)
        density = image/image.sum()/step**2
        im = ax.imshow(density, origin="lower", extent=extent, cmap="magma", norm=norm, interpolation="nearest")
        ax.set_title(titles[i], fontsize=13, loc="left", pad=9, color=colors[i], fontweight="bold")
        for key, style in [("d50_nm", "-"), ("d95_nm", (0, (4, 3)))]:
            ax.add_patch(Circle((0., 0.), w[key]*.5, ec="#c4fafa", fc="none", lw=1.25, ls=style))
        digits = 4 if flux else 3
        ax.text(.045, .955, f"D50   {w['d50_nm']:.{digits}f} nm\nD95   {w['d95_nm']:.{digits}f} nm",
                color="white", va="top", transform=ax.transAxes, fontsize=11, linespacing=1.45)
        current = f"{w['sample_pA']:.2f} pA" if flux else f"{w['sample_pA']:.1f} pA"
        ax.text(.955, .045, current, color="white", ha="right", transform=ax.transAxes)
        if flux:
            ax.text(.045, .045, f"Cc   {report[side]['cc_mm']:.5f} mm", color="white", transform=ax.transAxes)
            ax.text(.955, .955, f"C2   {report[side]['c2_um']:g} µm", color="white",
                    va="top", ha="right", transform=ax.transAxes)
        limit = .65 if cc else .9
        ticks = np.arange(-2, 3)*(.3 if cc else .4)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit), xlabel="x relative to centroid (nm)",
               xticks=ticks, yticks=ticks)
        if not i:
            ax.set_ylabel("y relative to centroid (nm)")
        diameter = 2.*np.hypot(x-cx, (x-cy)[:, None])
        bins = np.arange(0., 1.802, .002)
        power = np.histogram(diameter, bins, weights=image)[0]
        # Near-identical beams should leave both traces and quantiles visible.
        reference = flux and i == 0
        line = dict(color=colors[i], ls="--" if reference else "-", zorder=3 if reference else 2)
        curve.plot(bins[1:], np.cumsum(power)/image.sum(), **line, lw=2.4, label=titles[i])
        curve.scatter([w["d50_nm"], w["d95_nm"]], [.5, .95], color=colors[i], s=98 if reference else 42,
                      edgecolor="white", zorder=4 if reference else 5)
        if cc:
            # Maximum in each physical annulus retains the directional lobes.
            index = np.floor(diameter.ravel()/.02).astype(int)
            peak = np.zeros(index.max()+1)
            np.maximum.at(peak, index, image.ravel()/image.max())
            envelope.plot((np.arange(len(peak))+.5)*.01, peak, lw=1.9, **line)
    bar = fig.colorbar(im, cax=fig.add_subplot(grid[0, 2]))
    bar.set_label("Fraction of transmitted current per nm²", labelpad=10)
    curve.set(xlim=(0., 1.8), ylim=(0., 1.035), xlabel="Diameter around current centroid (nm)",
              ylabel="Enclosed current", yticks=[0, .25, .5, .75, .95])
    curve.yaxis.set_major_formatter(PercentFormatter(xmax=1, decimals=0))
    curve.grid(color="#dbe6eb", linewidth=.8)
    curve.set_axisbelow(True)
    curve.spines[["top", "right"]].set_visible(False)
    if cc:
        curve.set_xlim(0., 1.2)
        envelope.set(yscale="log", xlim=(0., .65), ylim=(1.e-4, 1.15),
                     xlabel="Radius from centroid (nm)", ylabel="Ring maximum / peak")
        envelope.grid(color="#dbe6eb", linewidth=.8)
        envelope.set_axisbelow(True)
        envelope.spines[["top", "right"]].set_visible(False)
        envelope.axvline(.25, color=ink, ls="--", lw=1.1)
        envelope.text(.263, .42, "0.25 nm", fontsize=9)
    curve.legend(loc="lower right", frameon=False, fontsize=9 if cc else 11)
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path, help="New report directory")
    parser.add_argument("--compare-only", action="store_true",
                        help="Repeat the matched comparison without the secondary grid sweep")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new report directory")
    report, maps = compare(args.before, args.after)
    records = [("comparison", report)]
    if not args.compare_only:
        records.append(("sensitivity", sensitivity(args.after)))
    args.output.mkdir(parents=True)
    for name, data in records:
        with (args.output / (name + ".json")).open("x", encoding="utf8") as stream:
            json.dump(data, stream, allow_nan=False, indent=2)
            stream.write("\n")
    draw(report, maps, args.output / "comparison.png")


if __name__ == "__main__":
    main()
