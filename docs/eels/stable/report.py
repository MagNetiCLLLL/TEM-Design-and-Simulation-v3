"""Plot signed strip data directly from the fixed-mesh detector and calibration packets."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from temsim.fem.eels_joint import load_result


def draw(root, output):
    records = {}
    for name in ("reference", "high"):
        r, a = load_result(root / "runs" / name)
        records[name] = r, a["loss_axis_ev"], a["readout_e"]
        del a
    cases = {}
    for label in ("specimen", "entry"):
        d = root / label
        s = json.loads((d / "stability.json").read_text(encoding="utf8"))
        path = d / "stability.npz"
        if hashlib.sha256(path.read_bytes()).hexdigest() != s["stability_sha256"]:
            raise ValueError("Changed doublet archive")
        for name, (r, axis, _) in records.items():
            if s["settings"][name]["exposure"] != r["sha256"]:
                raise ValueError("The doublet and its corresponding exposure differ")
        with np.load(path) as z:
            cases[label] = s["settings"], [z[f"high_{i}_doublet_readout_e"] for i in range(3)]

    ink, muted, rule = "#10283d", "#466077", "#d1dde5"
    hues = ("#006b8c", "#b45309", "#673ab7")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "text.color": ink,
            "xtick.color": muted,
            "ytick.color": muted,
            "axes.labelcolor": muted,
            "axes.edgecolor": rule,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "axes.titlelocation": "left",
            "axes.titlecolor": ink,
        }
    )
    fig = plt.figure(figsize=(15.2, 9.0), dpi=155, facecolor="white")
    g = fig.add_gridspec(
        2,
        2,
        left=0.069,
        right=0.974,
        top=0.83,
        bottom=0.112,
        hspace=0.46,
        wspace=0.21,
        width_ratios=[1.27, 1],
    )
    a, b, c, d = (fig.add_subplot(cell) for cell in g)
    fig.text(0.058, 0.93, "Si [110]   /   Native EELS readout", fontsize=22, fontweight="bold")
    n = records["high"][0]["column"]["emitted"]
    fig.text(
        0.058,
        0.885,
        f"Normal B     •     {n:,} launches     •     Finite detector PSF and electronic noise     •     No deconvolution",
        color=muted,
        fontsize=13,
    )
    for ax in (a, b, c, d):
        ax.grid(axis="y", color=rule, alpha=0.65, linewidth=0.8)
        ax.set_axisbelow(True)
    a.set_title("A    Measured Si spectrum near zero loss", pad=11)
    for j, name in enumerate(("reference", "high")):
        r, axis, y = records[name]
        color = ("#85929e", hues[0])[j]
        span = r["measurement"]["half_span_ev"]
        mask = y >= 0.5 * y.max()
        left, right = axis[mask][[0, -1]]
        label = ("Original", "Retuned")[j]
        a.plot(axis, y, color=color, lw=1.2, label=f"{label}    {span * 1000:.1f} meV")
        a.plot([left, right], [y.max() * 0.5] * 2, color=color, marker="|", ms=10, lw=2)
    a.set(
        xlim=(-0.32, 0.44),
        xlabel="Loss relative to projector reference (eV)",
        ylabel="Readout (e⁻ / channel)",
    )
    a.legend(loc="upper left", frameon=False, fontsize=10, title="Outer half-height span")
    b.set_title("B    Calibration at the specimen exit", pad=11)
    c.set_title("C    Ten-meV window about each valley", pad=11)
    data, signals = cases["specimen"]
    axis = records["high"][1]
    for k, (row, y) in enumerate(zip(data["high"]["cases"], signals)):
        m = row["doublet"]
        color = hues[k]
        b.plot(axis, y, color=color, lw=0.9, alpha=0.87, label=f"Group {k + 1}")
        if m.get("median_ratio") is None:
            continue
        peak = min(y[m["channels"]])
        delta = (axis - m["bottom_ev"]) * 1000
        c.plot(
            delta,
            y / peak,
            color=color,
            lw=1.4,
            marker=".",
            ms=3.6,
            label=f"Group {k + 1}    {m['median_ratio']:.2%}",
        )
        c.hlines(m["median_ratio"], -5, 5, color=color, lw=1.8, linestyle=":")
    b.set(xlim=(-0.2, 0.91), xlabel="Loss (eV)", ylabel="Readout (e⁻ / channel)")
    b.legend(frameon=False, loc="upper left", fontsize=10)
    c.axvspan(-5, 5, color="#dceaf0", alpha=0.6)
    c.axhline(0.20, color="#a52f31", ls="--", lw=1.3)
    c.set(
        xlim=(-14, 14),
        ylim=(0, 0.72),
        xlabel="Energy relative to measured minimum (meV)",
        ylabel="Fraction of weaker peak",
    )
    c.yaxis.set_major_formatter(PercentFormatter(1, 0))
    c.legend(frameon=False, loc="upper center", fontsize=9.5, ncol=3, columnspacing=0.9, handlelength=1.3)
    d.set_title("D    Median valley / weaker peak", pad=11)
    for row, name in enumerate(("reference", "high")):
        values = [
            fold["doublet"]["median_ratio"]
            for key in ("specimen", "entry")
            for fold in cases[key][0][name]["cases"]
        ]
        if any(v is None for v in values):
            raise ValueError(f"No separate maxima for {name}")
        d.bar(
            np.arange(6) + (row - 0.5) * 0.375,
            values,
            width=0.35,
            color=("#a0aeba", hues[0])[row],
            label=("Original", "Retuned")[row],
        )
    d.axhline(0.2, color="#a52f31", lw=1.5, ls="--", label="20% limit")
    d.set_xticks(np.arange(6), ["Si 1", "Si 2", "Si 3", "Entry 1", "Entry 2", "Entry 3"])
    d.set_ylim(0, 0.32)
    d.yaxis.set_major_formatter(PercentFormatter(1, 0))
    d.legend(fontsize=10, ncol=3, frameon=False, loc="upper center")
    d.set_xlabel("Point of calibration and group")
    fig.text(
        0.058,
        0.026,
        "A uses actual Si scattering.  B–D use a controlled 0.50 eV loss on half the zero-loss histories. The two tests reuse the same three disjoint groups.",
        fontsize=10,
        color=muted,
    )
    fig.savefig(output)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    draw(args.root, args.output)
