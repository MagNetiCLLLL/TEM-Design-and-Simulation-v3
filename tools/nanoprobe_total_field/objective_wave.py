"""Compare mapped FEM probes on identical launches at finer energy resolutions.

The fixed illumination records include the standard wave and a paraxial
Cc measurement. Reconstruct every additional wave from the verified specimen
states. Keep all transmitted charge, including power outside the plotted area.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem.diffraction import _axes
from temsim.fem.large_angle_wave import MAX_ENERGY_BINS, reconstruct
from temsim.fem.objective_coil import SCHEMA as COIL_SCHEMA
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace

if __package__:
    from . import threefold_report
else:
    import threefold_report


_SIDES = ("before", "after")
_RADII = (.25, .50, .75, 1.00)


def _tails(x, image, centroid):
    """Measure all power and the strongest directional lobe beyond each radius.

    Pixel-center cuts reproduce halo_metrics. Split edge pixels into 8 x 8
    subcells for a second estimate of the integrated power at each boundary.
    """
    cx, cy = centroid
    dx, dy = x-cx, x-cy
    pitch = x[1]-x[0]
    if min(-dx[0], dx[-1], -dy[0], dy[-1]) < max(_RADII):
        raise ValueError("Increase the field of view to contain every radial cut")
    radius = np.hypot(dx, dy[:, None])
    total, peak = image.sum(), image.max()
    offset = (np.arange(8)-3.5)*pitch/8.
    rows = {}
    for cut in _RADII:
        outside = image[radius > cut]
        mass = float(outside.sum())
        maximum = float(outside.max())
        iy, ix = np.nonzero((radius > cut-pitch) & (radius <= cut+pitch))
        sub = np.hypot(dx[ix, None, None]+offset, dy[iy, None, None]+offset[:, None])
        area = (sub > cut).mean(axis=(1, 2))
        split = image[radius > cut+pitch].sum()+area @ image[iy, ix]
        rows[f"{cut:.2f}"] = dict(radius_nm=cut, fraction=float(mass/total),
                                 current_pA=mass*1.e6, subpixel_fraction=float(split/total),
                                 peak_ratio=float(maximum/peak), peak_pA_nm2=float(maximum*1.e6/pitch**2))
    return rows


def _verify_pair(report, traces, records):
    """Require matching raw samples as well as equal total incident current."""
    flux = report.get("flux", {})
    if not flux.get("identical_arrivals") or flux["delta_pA"] != 0.:
        raise ValueError("Expected the identical transmitted population without current loss")
    first, second = traces
    for trace in traces:
        if (trace["C2_transmitted"] != trace["sample"]
                or not np.isclose(trace["C2_transmitted_nA"], trace["sample_nA"], rtol=1.e-10, atol=0.)):
            raise ValueError("An electron transmitted by C2 was lost before the specimen")
    a, b = (r["illumination"] for r in traces)
    if (a["foil_diameter_um"] != b["foil_diameter_um"]
            or any(a["lenses_A"][k] != b["lenses_A"][k] for k in ("C1", "C2"))):
        raise ValueError("Require unchanged C1 and C2 excitations and the same C2 stop")
    for key in ("schema", "kinetic_energy_eV", "energy_offsets_eV", "effective_object_mm"):
        if first["fixed_exit_cc"][key] != second["fixed_exit_cc"][key]:
            raise ValueError(f"Fixed-exit Cc comparison changed {key}")
    if not np.array_equal(records[0]["entrance_z_m"], records[1]["entrance_z_m"]):
        raise ValueError("Incident planes differ")
    left, right = (np.argsort(r["ray_ids"]) for r in records)
    for key in ("ray_ids", "parent_ids", "current_uA", "energy_eV", "entrance"):
        if not np.array_equal(records[0][key][left], records[1][key][right]):
            raise ValueError(f"Transmitted {key} changed on matched launches")


def _measure(metrics, x, image, count, current_pA):
    if (metrics["rays"] != count
            or not np.isclose(metrics["sample_pA"], current_pA, rtol=1.e-10, atol=0.)
            or not np.isclose(image.sum()*1.e6, current_pA, rtol=1.e-10, atol=0.)):
        raise ValueError("Reconstruction changed the specimen current or arrival count")
    if not abs(metrics["alpha95_mrad"]-35.) <= 1.:
        raise ValueError("Wave convergence semiangle outside 35 ± 1 mrad")
    row = {k: v for k, v in metrics.items() if k != "mode_diagnostics"}
    modes = metrics["mode_diagnostics"]
    row["min_effective_rays_per_channel"] = min(m["effective_rays"] for m in modes)
    row["channels"] = [{k: m[k] for k in ("mode_id", "energy_eV", "current_uA", "effective_rays")}
                       for m in modes]
    row["tails"] = _tails(x, image, metrics["centroid_xy_nm"])
    return row


def compare(before, after, *, bins=(32, 64), pixels=1024, pitch_nm=.006, phase_check=False):
    if not bins or any(type(n) is not int or not 1 <= n <= MAX_ENERGY_BINS for n in bins):
        raise ValueError(f"Select one or more energy channel counts between 1 and {MAX_ENERGY_BINS}")
    widths = sorted(set(bins))
    x, _ = _axes(pixels, pitch_nm)
    # This checks emission and stop hashes, the complete FEM field for each
    # setting, the prescribed baseline, the gun and all five column waists.
    report, standard_maps = threefold_report.compare(before, after)
    profile = load_profile(default_fem_profile())
    traces, records = zip(*(trial_trace(p, profile) for p in (before, after)))
    _verify_pair(report, traces, records)
    if traces[1]["illumination"].get("objective_field", {}).get("schema") == COIL_SCHEMA:
        report["objective_field_schema"] = COIL_SCHEMA
    report.update(schema="large-angle-objective-wave-v1", requested_energy_bins=widths,
                  column_crossovers=5, gun_crossovers=1,
                  scope="Same entrance coordinates, energies, parents, absolute weights and IDs. "
                        "All reconstructed waves use every specimen arrival. The primary wave uses "
                        "the finest requested energy grouping. Tail cuts use pixel centers relative "
                        "to the current centroid. Subpixel fractions split boundary pixels into 64 cells.")
    report["source"].update(c2_transmitted=traces[0]["C2_transmitted"],
                            entrance_z_m=float(records[0]["entrance_z_m"]))
    for side, trace, (axis, power, center) in zip(_SIDES, traces, standard_maps):
        summary = report[side]
        for key in ("common_wave", "common_arrivals", "common_aberrations"):
            summary.pop(key)
        summary.update(landings_sha256=trace["landings_sha256"], energy_checks=[],
                       standard_wave=dict(summary.pop("wave"), tails=_tails(axis, power, center)))
    # Match the summation order even when the archive writes rows in another order.
    for rays in records:
        order = np.argsort(rays["ray_ids"])
        for key in ("ray_ids", "parent_ids", "entrance", "end", "current_uA", "energy_eV"):
            rays[key] = rays[key][order]
    maps = []
    for n in widths:
        maps.clear()
        for side, rays in zip(_SIDES, records):
            wave, power = reconstruct(rays, energy_bins=n, pixels=pixels, pitch_nm=pitch_nm)
            row = _measure(wave, x, power, report["common_arrivals"], report["flux"][side+"_pA"])
            row["requested_bins"] = n
            report[side]["energy_checks"].append(row)
            maps.append((x, power, row["centroid_xy_nm"]))
            tail = row["tails"]["0.50"]
            print(f"{side}  {row['modes']}/{n} channels  D50 {row['d50_nm']:.7f} nm  "
                  f"D95 {row['d95_nm']:.7f} nm  alpha95 {row['alpha95_mrad']:.4f} mrad  "
                  f"third {row['third_harmonic_fraction']:.5%}  r > 0.50 nm  "
                  f"power {tail['fraction']:.5%}  peak {tail['peak_ratio']:.6%}  "
                  f"warnings {row['warnings']}", flush=True)
        a, b = (report[side]["energy_checks"][-1] for side in _SIDES)
        if a["channels"] != b["channels"]:
            raise ValueError("The energy groups or integrated channel weights differ")
    for side in _SIDES:
        report[side]["wave"] = {k: v for k, v in report[side]["energy_checks"][-1].items() if k != "channels"}
    if phase_check:
        report["phase_check"] = ("Use all residual offsets relative to the fitted scalar phase gradient "
                                 "as independent translations in each energy channel. This is an "
                                 "alternative coherence assumption, with each offset included once.")
        for side, rays in zip(_SIDES, records):
            wave, power = reconstruct(rays, energy_bins=widths[-1], pixels=pixels, pitch_nm=pitch_nm,
                                      phase_spread=True)
            row = _measure(wave, x, power, report["common_arrivals"], report["flux"][side+"_pA"])
            if row.pop("channels") != report[side]["energy_checks"][-1]["channels"]:
                raise ValueError("Phase check changed the energy groups or current weights")
            report[side]["phase_spread_wave"] = row
            print(side, "phase sensitivity D50 / D95 (nm)", row["d50_nm"], row["d95_nm"], flush=True)
    return report, maps


def draw(report, maps, output):
    """Show absolute density and two independent measures of the distant halo."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle
    from matplotlib.ticker import PercentFormatter

    ink = "#183349"
    colors = ("#974562", "#007b77")
    names = (("Previous boundary design", "Objective coil FEM")
             if report.get("objective_field_schema") == COIL_SCHEMA
             else ("Previous field", "Optimized objective field"))
    geometric = report.get("schema") == "geometric-wave-comparison-v1"
    if geometric:
        names = ("Objective coil FEM", "Geometric correction")
        if "outer_correction" in report["after"]:
            names = ("Geometric correction", "C83 and C90 correction")
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "text.color": ink,
                         "axes.edgecolor": "#a9bac8", "axes.labelcolor": ink,
                         "xtick.color": ink, "ytick.color": ink})
    fig = plt.figure(figsize=(12.6, 10.4), facecolor="#fbfcfd")
    fig.text(.072, .946, "Large Angle   /   Probe and outer sidelobes", fontsize=21, weight="bold")
    source = report["source"]
    fig.text(.073, .908, f"{source['count']:,} launches    ·    {report['common_arrivals']:,} matched arrivals"
             f"    ·    {report['after']['wave']['modes']} energy channels    ·    "
             f"{report['after']['c2_um']:g} µm C2    ·    5 column crossovers", fontsize=11)
    grid = fig.add_gridspec(2, 1, height_ratios=(2.1, 1.), hspace=.46, left=.078,
                            right=.928, top=.839, bottom=.098)
    top = grid[0].subgridspec(1, 3, width_ratios=[1., 1., .041], wspace=.17)
    lower = grid[1].subgridspec(1, 3, wspace=.38)
    cdf, integral, peaks = [fig.add_subplot(cell) for cell in lower]
    pitch = report["after"]["wave"]["pitch_nm"]
    highest = max(im.max() for _, im, _ in maps)*1.e6/pitch**2
    scale = LogNorm(highest*1.e-6, highest)
    for i, (side, (x, image, (cx, cy))) in enumerate(zip(_SIDES, maps)):
        ax = fig.add_subplot(top[i])
        w = report[side]["wave"]
        extent = np.tile([x[0]-.5*pitch, x[-1]+.5*pitch], 2)-np.repeat([cx, cy], 2)
        view = ax.imshow(image*1.e6/pitch**2, extent=extent, origin="lower", interpolation="nearest",
                         cmap="magma", norm=scale)
        ax.set_title(names[i], color=colors[i], fontsize=14, weight="bold", loc="left", pad=9)
        for key, style in (("d50_nm", "-"), ("d95_nm", (0, (4, 3)))):
            ax.add_patch(Circle((0., 0.), .5*w[key], ec="#d8ffff", fc="none", lw=1.2, ls=style))
        ax.text(.04, .96, f"D50   {w['d50_nm']:.4f} nm\nD95   {w['d95_nm']:.4f} nm",
                transform=ax.transAxes, color="white", va="top", fontsize=11, linespacing=1.45)
        ax.text(.96, .96, f"{w['sample_pA']:.2f} pA", transform=ax.transAxes,
                ha="right", va="top", color="white", fontsize=11)
        metric = (f"Third harmonic   {w['third_harmonic_fraction']:.2%}" if geometric
                  else f"Cc   {report[side]['cc_mm']:.5f} mm")
        ax.text(.04, .04, metric, transform=ax.transAxes, color="white")
        ax.text(.96, .04, f"α95   {w['alpha95_mrad']:.2f} mrad", transform=ax.transAxes,
                color="white", ha="right")
        ticks = np.arange(-2, 3)*.5
        ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), xticks=ticks, yticks=ticks,
               xlabel="x relative to centroid (nm)")
        if i == 0:
            ax.set_ylabel("y relative to centroid (nm)")
        radius = np.hypot(x-cx, (x-cy)[:, None])
        # The last bin includes the corners of the full wave grid.
        index = np.floor(radius.ravel()/.002).astype(int)
        mass = np.bincount(index, image.ravel())/image.sum()
        edges = np.arange(1, len(mass)+1)*.002
        style = dict(color=colors[i], ls="--" if i == 0 else "-", zorder=3-i, lw=2.1)
        cdf.plot(2.*edges, np.cumsum(mass), **style, label=names[i])
        cdf.scatter([w["d50_nm"], w["d95_nm"]], [.5, .95], color=colors[i],
                    s=84 if i == 0 else 32, edgecolor="white", zorder=4+i)
        integral.plot(edges[:-1], np.cumsum(mass[::-1])[::-1][1:], **style)
        # Maxima in 0.01 nm annuli retain narrow azimuthal lobes.
        ring = np.floor(radius.ravel()/.01).astype(int)
        envelope = np.zeros(ring.max()+1)
        np.maximum.at(envelope, ring, image.ravel()/image.max())
        peaks.plot((np.arange(len(envelope))+.5)*.01, envelope, **style)
    bar = fig.colorbar(view, cax=fig.add_subplot(top[2]))
    bar.set_label("Current density (pA / nm²)", labelpad=9)
    cdf.set(xlim=(0., 1.), ylim=(0., 1.035), yticks=[0., .25, .5, .75, .95],
            xlabel="Diameter (nm)")
    cdf.yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    cdf.legend(loc="lower right", frameon=False, fontsize=8.5)
    for ax in (integral, peaks):
        ax.set(yscale="log", xlim=(.25, 1.25), xticks=[.25, .50, .75, 1., 1.25],
               xlabel="Radius (nm)")
    integral.set_ylim(.002, .12)
    integral.set_yticks([.003, .01, .03, .1], ["0.3%", "1%", "3%", "10%"])
    peaks.set_ylim(2.e-6, .04)
    outside = [report[side]["wave"]["tails"]["0.50"] for side in _SIDES]
    for ax, key, caption in ((integral, "fraction", "Current"), (peaks, "peak_ratio", "Peak ratio")):
        start, end = (row[key] for row in outside)
        ax.text(.04, .80 if ax is peaks else .055, f"{caption} beyond 0.50 nm\n{start:.4%}  →  {end:.4%}",
                transform=ax.transAxes, linespacing=1.4, fontsize=9,
                bbox=dict(facecolor="white", edgecolor="none", alpha=.90))
    for ax, title in zip((cdf, integral, peaks), ("Enclosed current", "Current outside radius",
                                                 "Ring maximum / peak")):
        ax.set_title(title, loc="left", weight="bold", color=ink, pad=9)
        ax.set_axisbelow(True)
        ax.grid(color="#d9e6ec", lw=.85)
        ax.spines[["top", "right"]].set_visible(False)
    fig.text(.078, .024, "Circles enclose 50% (solid) and 95% (dashed) of the current.  "
             "Ring maxima use 0.01 nm radial steps.", fontsize=10, color="#46667a")
    fig.savefig(output, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("output", type=Path, help="New output directory")
    parser.add_argument("--bins", type=int, nargs="+", default=[32, 64],
                        help=f"Energy channel counts from 1 to {MAX_ENERGY_BINS} (default 32 64)")
    parser.add_argument("--pixels", type=int, default=1024, help="Square image width in pixels (default 1024)")
    parser.add_argument("--pitch-nm", type=float, default=.006,
                        help="Real-space pixel pitch in nm (default .006, use .004 with 1536 pixels)")
    parser.add_argument("--phase-check", action="store_true",
                        help="Check sensitivity to non-integrable displacements at the finest energy grid")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    report, maps = compare(args.before, args.after, bins=args.bins, pixels=args.pixels,
                           pitch_nm=args.pitch_nm, phase_check=args.phase_check)
    args.output.mkdir(parents=True)
    for side, (x, image, center) in zip(_SIDES, maps):
        summary = report[side]
        dest = args.output / f"wave_{side}.npz"
        np.savez_compressed(dest, x_nm=x, intensity_uA=image, centroid_xy_nm=center,
                            modes=summary["wave"]["modes"], field_sha256=summary["field_sha256"],
                            landings_sha256=summary["landings_sha256"])
        summary["wave_sha256"] = hashlib.sha256(dest.read_bytes()).hexdigest()
    with (args.output / "comparison.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
    draw(report, maps, args.output / "comparison.png")


if __name__ == "__main__":
    main()
