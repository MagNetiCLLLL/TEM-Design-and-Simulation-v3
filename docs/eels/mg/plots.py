"""Plot actual cap integration and verified detector channels."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from temsim.physics.mg_emission import receipt

INK = "#162b40"
TEAL = "#007c78"
BLUE = "#245aab"
AMBER = "#c45216"
GREY = "#728599"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#b7c4cc", "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": INK, "ytick.color": INK, "legend.frameon": False,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12})


def layout(title, note, *, size=(13.4, 7.4)):
    fig, ax = plt.subplots(2, 2, figsize=size)
    fig.subplots_adjust(left=.078, right=.96, top=.80, bottom=.098, wspace=.24, hspace=.64)
    fig.text(.048, .922, title, fontsize=21, fontweight="bold")
    fig.text(.05, .869, note, fontsize=12, color="#435d71")
    for chart in ax.flat:
        chart.grid(axis="y", color="#e5ebef")
        chart.set_axisbelow(True)
    return fig, ax.flat


def cap(folder):
    r = receipt()
    last = r["iterations"][-1]
    angle, lo, mean, hi, j, total = np.loadtxt(folder/"cap.csv", delimiter=",", skiprows=1).T
    current = r["target_uA"]
    fig, (a, b, c, d) = layout("Cold field emission   /   W(310) cap model",
        f"100 nm radius    ·    300 K    ·    {r['phi_ev']:.2f} eV work function    ·    "
        f"{last['extractor_V']:.2f} V extractor    ·    {current:.2f} µA total emission")
    a.set(title="Local normal field", ylabel="V / nm")
    a.fill_between(angle, lo, hi, color=TEAL, alpha=.28, label="Range inside each bin")
    a.plot(angle, mean, c=TEAL, lw=1.4, label="Mean at 0.10 nm")
    a.legend(loc="lower left", fontsize=9)
    b.set(title="Murphy–Good current density", ylabel="A / m²")
    b.semilogy(angle, j, color=BLUE, lw=1.7)
    c.set(title="Integrated current over annular area", ylabel="µA", ylim=(0, 16))
    edges = angle + (angle[1] - angle[0])/2
    c.plot(edges, total, color=AMBER, lw=2.)
    for level in (.5, .95):
        pos = np.interp(level*current, total, edges)
        c.plot([pos, pos], [0, level*current], ls=":", color=INK)
        c.scatter([pos], [level*current], color=INK, s=19, zorder=4)
        c.annotate(f"{level:.0%} at {pos:.1f}°", xy=(pos, level*current), xytext=(5, -19), textcoords="offset points")
    for ax in a, b, c:
        ax.set(xlim=(0, 80), xlabel="Polar angle from apex (degrees)")
    d.set(title="Stationary Poisson iteration", ylabel="Max. potential change (µV)")
    n = np.arange(1, 1+len(r["iterations"]))
    d.semilogy(n, [x["delta_V"]*1.e6 for x in r["iterations"]], "o-", color=BLUE, lw=2.)
    d.set(xticks=n, xlabel="Current-regulated solve")
    d.axhline(20, lw=1.3, ls="--", color=AMBER, label="20 µV threshold")
    d.legend(loc="upper right")
    fig.savefig(folder/"emission.png", dpi=155)
    plt.close(fig)


def spectrum(folder):
    r = json.loads((folder/"validation.json").read_text(encoding="utf8"))
    origin = r["survey"]["zero_calibration"]["zero_ev"]
    data = {}
    with (folder/"channels.csv").open(encoding="utf8") as f:
        next(f)
        for name, _, *row in csv.reader(f):
            data.setdefault(name, []).append([float(k) for k in row])
    x, hits, psf, readout, current = np.loadtxt(folder/"survey.csv", delimiter=",", skiprows=1).T
    main = r["frames"]["spread"]
    mono = r["frames"]["mono"]
    fig, (a, b, c, d) = layout("Vacuum EELS   /   measured zero and extended tail",
        f"Normal B    ·    {r['stages']['emitted']['count']:,} launches    ·    13.28 mm/eV    ·    "
        f"Independent zero at {origin:+.5f} eV    ·    Native channels, no deconvolution", size=(14.1, 8.1))
    a.set(title=f"Cold FEG   ·   {main['fwhm_ev']*1.e3:.1f} meV FWHM",
          ylabel="Electrons / pixel", xlabel="Loss from calibrated peak (eV)", xlim=(-.68, 1.03))
    a.plot(x, hits, color="#9cbed8", lw=.65, label="Direct hits")
    a.plot(x, readout, color=BLUE, lw=1.4, label="PSF + read noise")
    a.axvline(0, ls=":", lw=1., color=INK)
    a.axhline(readout.max()/2, ls="--", lw=.8, color=GREY)
    a.legend(loc="upper right", fontsize=9)
    b.set(title=f"Mono at object plane   ·   {mono['fwhm_ev']*1.e3:.2f} meV FWHM",
          ylabel="Electrons / pixel", xlabel="Loss from mono reference (meV)")
    xm, nh, _, yr, _ = np.array(data["mono"]).T
    width = max(4*mono["fwhm_ev"], .025)*1.e3
    b.set_xlim(-width, width)
    b.step(xm*1.e3, nh, color="#9cbed8", lw=1., where="mid", label="Direct hits")
    b.plot(xm*1.e3, yr, color=TEAL, lw=1.6, label="PSF + read noise")
    b.axhline(yr.max()/2, ls="--", lw=.8, color=GREY)
    b.legend(fontsize=9)
    c.set(title="Long tail   ·   observed hits only", ylabel="Hits / 25 meV",
          xlabel="Loss from calibrated peak (eV)", yscale="log", xlim=(-.25, x[-1]))
    bins = np.arange(-.25, x[-1]+.025, .025)
    old = np.array(data["baseline"]).T
    for axis, mass, color, name in [(x, hits, BLUE, "Three windows"), (old[0]-origin, old[1], AMBER, "Previous centre")]:
        y = np.histogram(axis, bins=bins, weights=mass)[0]
        c.stairs(np.where(y > 0, y, np.nan), bins, baseline=None, color=color, label=name, lw=1.6)
    c.axvline(old[0].max()-origin, color=AMBER, ls=":", lw=1.1)
    c.legend(fontsize=9)
    d.set(title="Unique trajectories on the active strip", xlabel="Fraction of projector survivors (%)")
    n = r["stages"]["passed_projector"]["count"]
    for i, (name, count, color) in enumerate([
            ("Old centre", r["frames"]["baseline"]["detected"], AMBER),
            ("New centre", main["detected"], GREY),
            ("Three windows", r["survey"]["distinct_hits"], BLUE),
            ("Wide check", r["frames"]["wide"]["detected"], TEAL)]):
        d.barh(i, count/n*100, height=.55, color=color)
        d.text(2., i, name, ha="left", va="center", color="white", fontweight="bold")
        d.text(count/n*100-1.5, i, f"{count:,}", ha="right", va="center", color="white")
    d.set(xlim=(0, 101), yticks=[])
    d.invert_yaxis()
    fig.savefig(folder/"comparison.png", dpi=155)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(13.4, 4.8))
    fig.subplots_adjust(left=.068, right=.975, wspace=.18, top=.68, bottom=.16)
    fig.text(.043, .875, "Count spectrum and current profile", fontsize=20, fontweight="bold")
    fig.text(.044, .785, "Same impacts, each curve normalized to its own maximum. Only counts include electronic noise.",
             color="#435d71", fontsize=12)
    for ax, name, title in zip(axes, ("spread", "mono"), ("Cold FEG", "Mono at object plane")):
        x, _, ro, weighted = np.loadtxt(folder/(name+"-response.csv"), delimiter=",", skiprows=1).T
        frame = r["frames"][name]
        mid = origin if name == "spread" else 0.
        ax.set(title=title, xlabel="Loss relative to reference (eV)", ylabel="Relative intensity", ylim=(-.03, 1.08))
        ax.plot(x-mid, ro/ro.max(), c=BLUE, lw=1.5,
                label=f"Counts + PSF + noise   {1000*frame['fwhm_ev']:.1f} meV")
        ax.plot(x-mid, weighted/weighted.max(), c=AMBER, lw=1.2,
                label=f"Current + PSF   {1000*frame['weighted_psf']['fwhm_ev']:.1f} meV")
        ax.axhline(.5, lw=.85, color=GREY, ls="--")
        ax.legend(loc="upper left", bbox_to_anchor=(-.02, 1.02), fontsize=7.5)
    fig.savefig(folder/"weighting.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    root = p.parse_args().folder
    cap(root)
    if (root/"validation.json").is_file():
        spectrum(root)
