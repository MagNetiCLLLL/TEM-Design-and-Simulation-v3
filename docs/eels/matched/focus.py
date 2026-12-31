"""Plot current fractions from the paired reintegration, on the physical plane."""
from pathlib import Path
import json

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot(root):
    pair = json.loads((root/"paired.json").read_text(encoding="utf8"))
    with np.load(root/"probe.npz") as f:
        maps = dict(f)
    info = pair["after"]
    with plt.rc_context({"font.size": 10, "text.color": "#132d45", "axes.labelcolor": "#132d45",
                         "axes.spines.right": False, "axes.spines.top": False, "axes.edgecolor": "#8194a8"}):
        fig = plt.figure(figsize=(14.5, 5.7), facecolor="white")
        grid = fig.add_gridspec(1, 3, left=.055, right=.973, top=.74, bottom=.2,
                                wspace=.31, width_ratios=[1, 1, 1.16])
        fig.text(.055, .896, "Normal B    /    Current at the object plane", fontsize=20, weight="bold")
        fig.text(.055, .833, f"Regulated Cold FEG     •     {info['sample']:,} identical arrivals"
                 f"     •     {info['sample_pA']*.001:.6f} nA     •     100 µm C2 aperture"
                 "     •     Vacuum, geometric rays", fontsize=12)
        ax = fig.add_subplot(grid[2])
        ax.set_title("Encircled current", loc="left", weight="bold", pad=12)
        ax.set(xscale="log", xlim=(.01, 150), ylim=(0, 103), yticks=[0, 25, 50, 75, 95],
               xlabel="Diameter about centroid (nm)", ylabel="Current fraction (%)")
        ax.grid(True, color="#c7d4df", alpha=.65)
        for j, (key, title, color) in enumerate([("before", "Original relay", "#be5126"),
                                                ("after", "Matched relay", "#006c8a")]):
            m = pair["before"]["geometric_probe"] if not j else info
            axis = fig.add_subplot(grid[j])
            limits = maps[key+"_edges_nm"][[0, -1]]
            density = maps[key].T
            axis.set_facecolor("#071122")
            axis.imshow(density / density.max(), origin="lower", extent=np.tile(limits, 2),
                        cmap="magma", norm=mpl.colors.LogNorm(.0003, 1), interpolation="nearest")
            for d, ls in [(m["d50_nm"], "-"), (m["d95_nm"], "--")]:
                axis.add_patch(plt.Circle((0, 0), d/2, fill=False, edgecolor="#7ff8fb", ls=ls, lw=1.15))
            axis.set(xlabel="x (nm)", ylabel="y (nm)")
            axis.set_title(title + f"    /    D50 {m['d50_nm']:.3f} nm", loc="left", weight="bold", pad=12)
            ax.plot(maps["diameter_nm"], maps[key+"_fraction"]*100, color=color,
                    label=title.split()[0] + f"   D95 {m['d95_nm']:.3f} nm", lw=2.5)
            ax.scatter([m["d50_nm"], m["d95_nm"]], [50, 95], s=27, color=color, zorder=5)
        ax.legend(frameon=True, framealpha=1, edgecolor="none", loc="lower center",
                  bbox_to_anchor=(.632, .396), fontsize=8.5)
        fig.text(.055, .053, "Maps use different spatial scales. Log colour shows each bin relative to the panel maximum."
                 "   Solid circle  D50     /     Dashed circle  D95     /     Curves include off-map arrivals.",
                 color="#455d73")
        fig.savefig(root/"focus.png", dpi=160)
        plt.close(fig)


if __name__ == "__main__":
    plot(Path(__file__).parent)
