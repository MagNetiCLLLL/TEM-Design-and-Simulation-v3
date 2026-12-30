"""Plot the three pre-transport sampling controls. The detector has separate figures."""

from pathlib import Path
import json
import argparse

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root, output):
    data = np.genfromtxt(root/"source.csv", names=True, delimiter=",")
    stats = json.loads((root/"source.json").read_text(encoding="utf8"))
    x = data["minus_offset_ev"]
    navy, grey = "#152e43", "#4e6477"
    with mpl.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": grey, "xtick.color": grey, "ytick.color": grey,
                         "text.color": navy, "axes.edgecolor": "#b7c7d2"}):
        fig, axes = plt.subplots(1, 3, figsize=(15.2, 5.15), dpi=145, sharex=True)
        fig.subplots_adjust(left=.061, right=.983, bottom=.24, top=.69, wspace=.26)
        fig.text(.04, .89, "What causes the spikes?", weight="bold", size=21)
        fig.text(.04, .816, f"Source only    /    {stats['diagnostic_pairs']:,} pairs"
                 "    /    identical radial sites in the innermost angular band"
                 "    /    1 meV bins", color=grey)
        for ax, key, name, ink in zip(
            axes, ["legacy", "frozen_young", "fresh_young"],
            ["Fixed normal energy", "Young, reused by site", "Young, redrawn per pair"],
            ["#6B6D95", "#ae4814", "#006c88"],
        ):
            s = stats[key]
            ax.set_title(name, fontsize=14, weight="bold", loc="left", pad=24, color=ink)
            ax.text(0, 1.025, f"{s['energy_draws']:,} energies   ·   {s['empty_fraction']:.1%} empty bins",
                    transform=ax.transAxes, fontsize=10.5)
            ax.vlines(x, 0, data[key], color=ink, linewidth=.75)
            ax.grid(axis="y", color="#dfe7ed", linewidth=.8)
            ax.set_axisbelow(True)
            ax.set_ylim(bottom=0)
            ax.set_xlim(-1.28, 1.28)
            ax.set_xlabel("Negative launch energy offset (eV)")
        axes[0].set_ylabel("Pairs per bin")
        fig.text(.04, .049, "Empty bins are counted between the 10th and 90th percentiles. "
                 "The vertical scales vary by panel. These controls precede gun and EELS transport.",
                 color=grey, fontsize=10)
        fig.savefig(output, facecolor="white")
        plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    plot(args.measurements, args.output)
