"""Compare native detector channels at three dispersions with the matched mono reference."""

from pathlib import Path
import json

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(folder):
    data = np.genfromtxt(folder/"channels.csv", names=True, delimiter=",")
    measured = json.loads((folder/"comparison.json").read_text(encoding="utf8"))
    controls = json.loads((folder/"source.json").read_text(encoding="utf8"))
    navy, grey, cyan, orange, blue = "#162e43", "#4e6477", "#007d78", "#bd5528", "#2358a5"
    with mpl.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": grey, "xtick.color": grey, "ytick.color": grey,
                         "text.color": navy, "axes.edgecolor": "#b7c7d2"}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(15.2, 5.9), width_ratios=[1, 1.72], dpi=150)
        fig.subplots_adjust(left=.073, right=.971, bottom=.223, top=.71, wspace=.21)
        fig.text(.043, .893, "Cold FEG in vacuum", weight="bold", size=22)
        fig.text(.043, .83, "Normal B    /    1,048,576 launches    /    463,290 projector exits"
                 "    /    fixed meshes    /    point spread and read noise included", color=grey)
        left.set_title("Mono at the object plane", loc="left", fontsize=14, weight="bold", pad=10)
        right.set_title("Same emitted energy spread at three dispersions",
                        loc="left", fontsize=14, weight="bold", pad=10)
        x = data["ev"]
        y = data["mono_readout_e"]
        left.fill_between(x*1e3, data["mono_counts"]/1000, step="mid", color="#dce6ee", label="Raw hits")
        left.plot(x*1e3, y/1000, "o-", markersize=3.5, color=blue, label="Readout")
        left.set_xlim(-14, 14)
        left.set_ylim(bottom=0)
        left.set_ylabel("Thousands of electrons per channel")
        left.set_xlabel("Reference − kinetic energy (meV)")
        left.legend(loc="upper left", frameon=False, fontsize=10)
        fwhm = measured["mono"]["readout"]["fwhm_ev"]
        left.text(.58, .48, f"{fwhm*1e3:.3f} meV\nFWHM", color=blue, weight="bold", transform=left.transAxes)
        right.axvspan(x[-1], 2.35, color="#fcf1ea", alpha=.76, lw=0)
        for name, label, hue, width in [("wide", "1,600", blue, 2.3), ("mid", "4,800", cyan, 1.6),
                                        ("spread", "13,280", orange, 1.2)]:
            if name == "spread":
                axis, signal = x, data["spread_readout_e"]
                record = measured["spread"]
            else:
                survey = np.genfromtxt(folder/(name+".csv"), names=True, delimiter=",")
                axis, signal = survey["ev"], survey["readout_e"]
                record = controls[name]
            right.plot(axis, signal/signal.max(), color=hue, lw=width,
                       label=f"{label} µm/eV    ·    {record['detected']:,} hits    ·    "
                             f"{record['readout']['fwhm_ev']*1000:.1f} meV")
        right.axvline(x[-1], color=orange, linestyle="--", lw=.85)
        right.text(x[-1]+.035, .505, "Outside the 13,280 µm/eV strip", fontsize=10, color=orange)
        right.legend(loc="upper right", frameon=False, fontsize=10)
        right.set_xlim(.25, 2.35)
        right.set_ylim(-.01, 1.08)
        right.set_xlabel("Reference − kinetic energy (eV)")
        right.set_ylabel("Readout / peak")
        for ax in (left, right):
            ax.grid(axis="y", color="#dfe7ed", linewidth=.8)
            ax.set_axisbelow(True)
        fig.text(.043, .063, "Native channels without deconvolution. The right panel uses peak normalization only. "
                 "The zero-loss peak retains the instrument reference offset.", color=grey, fontsize=10)
        fig.savefig(folder/"coverage.png", facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    draw(Path(__file__).resolve().parent)
