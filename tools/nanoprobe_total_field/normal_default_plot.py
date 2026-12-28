"""Plot current containment, energy dependence and counted Si [110] dumbbell data."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from matplotlib.colors import PowerNorm
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

from temsim.fem import normal_default
from temsim.fem.detector_counts import load_scan

if __package__:
    from .normal_default_check import measure
else:
    from normal_default_check import measure


def _containment(ax, radii, power, label, color):
    # Display the cumulative power on a 1 pm diameter grid. Markers in the
    # report use the unbinned CDF (wave boundary pixels use 8x8 subcells).
    edges = np.arange(901.)
    current = np.histogram(radii.ravel()*2000, bins=edges, weights=power.ravel())[0]
    ax.plot(edges[1:], current.cumsum()/power.sum(), label=label, color=color, linewidth=2)


def draw(folder, illumination):
    row = measure(illumination, folder)
    with np.load(illumination/"landings.npz", allow_pickle=False) as data:
        end, energy, current = (data[k] for k in ("end", "energy_eV", "current_uA"))
    weights = current/current.sum()
    xy = (end[:, :2]-weights @ end[:, :2])*1.e9
    slope = end[:, 2:]
    angle = np.linalg.norm(slope, axis=1)
    pos = np.sum(xy*slope, axis=1)/np.maximum(angle, 1.e-25)
    energy -= weights @ energy
    fig = Figure(figsize=(12.5, 9.1), layout="constrained", facecolor="white")
    a, b, c, d = fig.subplots(2, 2).ravel()
    navy, teal, red = "#183854", "#047967", "#b14124"
    for ax in (a, b, d):
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#dce5eb", linewidth=.7)
    fig.suptitle("Nanoprobe Normal    /    100,000 launches    /    100 µm C2", fontsize=17,
                 color=navy, weight="bold")
    for ax, title in zip((a, b, c, d), ("A   Current inside a centred disk", "B   Radial displacement by energy",
                                       "C   Si [110] HAADF counts", "D   Central row of the detector scan")):
        ax.set_title(title, loc="left", pad=12, color=navy, fontsize=13, weight="bold")
    _containment(a, np.linalg.norm(xy, axis=1), current, "Geometric", navy)
    with np.load(folder/"wave128"/"wave.npz") as data:
        x, (cx, cy) = data["x_nm"], data["centroid_xy_nm"]
        _containment(a, np.hypot(x[None, :]-cx, x[:, None]-cy), data["intensity_uA"],
                     "Wave, 128 groups", teal)
    a.axhline(.95, color=red, linestyle=":", linewidth=1.2)
    a.axvline(136, color=red, linestyle="--", label="136 pm screen")
    a.set(xlim=(0, 900), ylim=(0, 1.03), xlabel="Diameter (pm)", ylabel="Fraction of total current")
    a.yaxis.set_major_formatter(PercentFormatter(1.))
    a.legend(loc="lower right", frameon=False)
    hist, xe, ye = np.histogram2d(energy, pos*1000, bins=(75, 80), weights=current*1.e6)
    density = b.pcolormesh(xe, ye, hist.T, shading="flat", cmap="Blues", norm=PowerNorm(.4, vmin=0.))
    b.set(xlabel="Energy relative to the weighted mean (eV)", ylabel="Position along ray slope (pm)")
    fig.colorbar(density, ax=b, label="Current per bin (pA)", shrink=.79)
    axis, _, frames, meta = load_scan(folder/"haadf"/"si110.npz")
    axis = axis*1000
    extent = axis[-1]+(axis[1]-axis[0])/2
    image = c.imshow(frames["detected"], origin="lower", extent=(-extent, extent, -extent, extent),
                     interpolation="nearest", cmap="inferno", vmin=0)
    c.set(xlabel="[001] (pm)", ylabel="[1 −1 0] (pm)")
    fig.colorbar(image, ax=c, label=f"Electrons per {meta['dwell_us']:g} µs dwell", shrink=.79)
    scan = row["haadf"]["line"]
    counts = np.array(scan["line_counts"])
    left, right = axis[scan["nominal_indices"]]
    for i, x in enumerate((left, right)):
        d.axvline(x, color=red, linestyle="--", label="Nominal columns" if i == 0 else None)
    d.errorbar(axis, counts, yerr=np.sqrt(counts), fmt="o-", color=teal, linewidth=1.8, markersize=5,
               capsize=3, label="Detector hits ± √N")
    d.set(xlabel="[001] (pm)", ylabel="Detected electrons", ylim=(0, 1.19*max(counts)))
    d.legend(loc="lower center", frameon=False, ncols=2, fontsize=9)
    fig.savefig(folder/"comparison.png", dpi=170)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--illumination", type=Path, default=normal_default.preview_dir())
    args = parser.parse_args()
    draw(args.folder, args.illumination)
