"""Compare the signed C90 projection, C83 vector and current at physical radii."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def draw(report, audit, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import MaxNLocator, PercentFormatter

    sides = [report[k] for k in ("before", "after")]
    if (report["schema"] != "geometric-wave-comparison-v1" or "outer_correction" not in sides[1]
            or sides[0]["source"] != sides[1]["source"] or audit["schema"] != "outer-continuous-disk-v1"
            or any(report[k]["wave_sha256"] != audit[k]["wave_sha256"] for k in ("before", "after"))):
        raise ValueError("Expected the audited outer correction and corresponding reference wave")

    ink, muted, grid = "#18354c", "#455f72", "#d8e2ea"
    colors = ("#994663", "#007976")
    names = ("Previous geometry", "C83 and C90 correction")
    plt.rcParams.update({"font.family": "DejaVu Sans", "text.color": ink, "font.size": 11,
                         "axes.labelcolor": ink, "ytick.color": muted, "xtick.color": muted})
    fig = plt.figure(figsize=(12.6, 8.6), facecolor="#fbfcfd")
    fig.text(.065, .93, "Large Angle   /   High-order terms and outer current", fontsize=20, weight="bold")
    fig.text(.066, .885, f'{report["source"]["count"]:,} launches   ·   {report["common_arrivals"]:,} matched arrivals'
             f'   ·   {report["source"]["sample_pA"]:.3f} pA   ·   {sides[1]["wave"]["modes"]} energy groups',
             fontsize=11.5, color=muted)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(colors, names)], loc="upper left",
               bbox_to_anchor=(.057, .865), ncol=2, frameon=False, columnspacing=2.)
    fig.text(.066, .766, "Effective radial errors at 35 mrad (pm)", fontsize=13, weight="bold")
    fig.text(.56, .766, "Displacement RMS (pm)", fontsize=13, weight="bold")
    polar = fig.add_axes([.126, .557, .327, .167], facecolor="none")
    rms = fig.add_axes([.682, .557, .255, .167], facecolor="none")
    labels = ["C83", "C90"]
    rms_labels = ["Threefold", "Orders 5–9"]
    for ax, ticks in ((polar, labels), (rms, rms_labels)):
        for i, side in enumerate(sides):
            s = side["aberrations"]
            terms = s["polar"]["fits"]["9"]["terms"]
            val = ([terms[k]["radial_at_35_mrad_pm"] for k in labels] if ax is polar else
                   [1000*s["threefold_rms_nm"], 1000*s["high_order_rms_nm"]])
            bar = ax.barh(np.arange(2)+(i-.5)*.32, val, height=.26, color=colors[i])
            ax.bar_label(bar, fmt="%.2f", padding=4, fontsize=10, color=colors[i])
        ax.set_yticks([0, 1], ticks)
        ax.invert_yaxis()
        ax.set_axisbelow(True)
        ax.axvline(0., color="#92a7b8", lw=1.)
        ax.tick_params(length=0, pad=5)
        ax.grid(axis="x", color=grid, lw=.7)
        ax.spines[:].set_visible(False)
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo*1.3, hi*1.28)
    fig.text(.066, .468, "Current outside each radius (pA)", fontsize=13, weight="bold")
    fig.text(.56, .468, "Change in current and strongest peak", fontsize=13, weight="bold")
    power = fig.add_axes([.096, .173, .357, .243], facecolor="none")
    diff = fig.add_axes([.596, .173, .341, .243], facecolor="none")
    for i, name in enumerate(("before", "after")):
        data = audit[name]["outer"]
        radii = list(map(float, data))
        values = [v["current_pA"] for v in data.values()]
        power.plot(radii, values, color=colors[i], lw=1.9, ls=("--", "-")[i], marker=("o", "D")[i],
                   ms=(7, 4.5)[i], mfc=("#fbfcfd", colors[i])[i], label=names[i])
    power.set_yscale("log")
    power.set_xticks([.25, .50, .75, 1., 1.5, 2.])
    power.set_yticks([.6, 1., 2., 4., 8.], ["0.6", "1", "2", "4", "8"])
    power.minorticks_off()
    for ax in (power, diff):
        ax.set_xlabel("Radius from centroid (nm)", labelpad=7)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis="y", color=grid, lw=.8)
        ax.tick_params(length=0, pad=6)
    other = ("#007976", "#466394")
    tails = [s["wave"]["tails"] for s in sides]
    keys = list(tails[0])
    for i, k in enumerate(("current_pA", "peak_pA_nm2")):
        data = [100*(tails[1][r][k]/tails[0][r][k]-1.) for r in keys]
        bars = diff.bar(np.arange(len(keys))+(i-.5)*.35, data, width=.29,
                        color=other[i], label=("Integrated current", "Peak density")[i])
        diff.bar_label(bars, fmt="%+.1f", fontsize=9.5, padding=3, color=other[i])
    diff.set_xticks(range(len(keys)), keys)
    diff.yaxis.set_major_locator(MaxNLocator(nbins=8, integer=True))
    diff.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    diff.axhline(0., color="#92a7b8", lw=1.)
    diff.margins(y=.23)
    diff.legend(frameon=False, ncol=2, fontsize=9.5, loc="upper center", bbox_to_anchor=(.5, 1.16))
    fig.text(.066, .061, "Top left uses the ninth-order scalar projection. C83 is a magnitude and C90 retains its sign.",
             color=muted, fontsize=10)
    fig.text(.066, .031, "Bottom left integrates a continuous disk. Bottom right uses the original pixel-center cuts."
             " Negative changes indicate less current or lower peaks.", color=muted, fontsize=10)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("audit", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh plot file")
    draw(json.loads(args.comparison.read_text(encoding="utf8")),
         json.loads(args.audit.read_text(encoding="utf8")), args.output)


if __name__ == "__main__":
    main()
