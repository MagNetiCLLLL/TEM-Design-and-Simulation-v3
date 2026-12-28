"""Compare the three measured FEM designs from one invocation of illumination.py."""
import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from temsim.fem.illumination import MODE_REPORT


def draw(folder, output):
    figure = Figure(figsize=(12, 7.7), facecolor="#f6f8fa")
    axes = figure.subplots(3, 1, sharex=True)
    figure.subplots_adjust(left=.078, right=.96, bottom=.10, top=.83, hspace=.50)
    ink = "#16344c"
    figure.text(.046, .943, "FEM illumination through the corrected column", color=ink,
                fontsize=19, weight="bold")
    figure.text(.046, .902, "Split C1/C2 design   /   300 kV   /   64 arriving rays per panel   /   "
                "Orange markers show weighted two-dimensional waists", color="#456275", fontsize=11)
    names = ("Nanoprobe Normal", "Nanoprobe Large", "Microprobe")
    reference = None
    for (mode, key), ax, title in zip(MODE_REPORT.items(), axes, names, strict=True):
        path = folder / mode
        report = json.loads((path / "result.json").read_text(encoding="utf-8"))
        plan, measurement = report["illumination"], report["geometric_probe"]
        identity = (plan["reference"], report["source_sampling"], plan["split"])
        if reference is None:
            reference = identity
        if plan["mode"] != mode or plan["geometry"] != "split" or identity != reference:
            raise ValueError("Select matching split geometries and emissions")
        with np.load(path / "paths.npz", allow_pickle=False) as archive:
            x = archive["xy_mm"][archive["groups"] == 3, :, 0]*1000
            z = archive["z_mm"]
            if str(archive["field_sha"]) != report["field_sha256"] or len(x) != 64:
                raise ValueError("Need 64 representative arrivals for each matching field")
        waists = [w for row in report[key]["intervals"].values() for w in row["waist_z_mm"]]
        ax.set_facecolor("white")
        ax.axhline(0, color="#d9e1eb", linewidth=.65)
        ax.plot(z, x.T, lw=.56, color="#127998", alpha=.38)
        for waist in waists:
            ax.axvline(waist, color="#db6018", lw=.85, ls="--", zorder=3)
        ax.scatter(waists, np.zeros(len(waists)), s=22, color="#db6018", zorder=4, edgecolors="white", lw=.6)
        ax.set_title(title, loc="left", color=ink, weight="bold", fontsize=12, pad=8)
        ax.set_title(f"C2 {plan['foil_diameter_um']:g} µm    ·    α95 {measurement['alpha95_mrad']:.3f} mrad"
                     f"    ·    {len(waists)} waists    ·    {report[key]['status']}", loc="right",
                     color=ink, fontsize=10, pad=8)
        ax.set_ylabel("X  (µm)", color=ink)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["bottom", "left"]].set_color("#b1c3ca")
        ax.tick_params(colors=ink, labelsize=9)
        ax.set_xlim(z[0], z[-1])
    axes[-1].set_xlabel("Axial distance from tip  (mm)", color=ink)
    figure.savefig(output, dpi=160)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    draw(args.folder, args.output)
