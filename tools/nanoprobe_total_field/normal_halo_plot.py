"""Plot matched Si [110] HAADF scan origins and the independent Normal halo audit."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from temsim.fem.detector_counts import load_scan
from temsim.paths import bundled_root

if __package__:
    from .normal_figures import GRID, INK, NOTE, _clean
else:
    from normal_figures import GRID, INK, NOTE, _clean


PREVIOUS = bundled_root() / "docs/nanoprobe/data/normal_sixfold/check_100k/haadf/si110.npz"
RADII = ("0.50", "0.75", "1.00", "1.25", "1.50", "2.00")
COLORS = ("#a14328", "#006f77", "#677689")


def _read(folder):
    audit = json.loads((folder/"halo.json").read_text(encoding="utf8"))
    if audit["schema"] != "normal-halo-audit-v1":
        raise ValueError("Expected a paired Normal halo audit")
    paths = (folder/"unregistered/si110.npz", folder/"haadf/si110.npz", PREVIOUS)
    scans = [load_scan(path) for path in paths]
    x, _, _, meta = scans[0]
    if (len(x) != 17 or not np.allclose(x, np.linspace(-x[-1], x[-1], 17), rtol=0., atol=1.e-12)
            or meta["beam"] != "[110]" or meta["scan_x"] != "[001]" or meta["scan_y"] != "[1,-1,0]"
            or meta.get("scan_registration") is not None):
        raise ValueError("Expected a centered 17 x 17 Si [110] control scan")
    for (axis, _, _, row), side in zip(scans, ("after", "after", "before")):
        if (row["field_sha256"] != audit[side]["field_sha256"] or not np.array_equal(x, axis)
                or any(row[k] != meta[k] for k in ("beam", "scan_x", "scan_y", "column_separation_nm",
                                                   "dwell_us", "thickness_nm", "cif_sha256"))
                or not np.isclose(row["sample_pA"], meta["sample_pA"], rtol=1.e-10, atol=0.)
                or not np.isclose(row["sample_pA"], audit[side]["ray"]["sample_pA"], rtol=1.e-10, atol=0.)):
            raise ValueError("Detector scans and halo audit require matching fields, specimen, grid and dose")
    current = scans[1][3]
    if (any(current[k] != meta[k] for k in ("shot_seed", "source_sampling", "landings_sha256",
                                            "pitch_nm", "pixels", "detector_mrad"))
            or current["projection"]["geometry"] != meta["projection"]["geometry"]
            or current["projection"]["calibration"]["currents_a"] != meta["projection"]["calibration"]["currents_a"]
            or len(current["modes"]) != len(meta["modes"])):
        raise ValueError("Only the scan origin should change between the two new HAADF scans")
    images = [arrays["detected"] for _, _, arrays, _ in scans]
    return audit, x*1000., images, current


def _maps(fig, x, images, names, column):
    step = x[1]-x[0]
    extent = (x[0]-step/2, x[-1]+step/2)*2
    high = max(int(image.max()) for image in images)
    for i, (left, image, name) in enumerate(zip((.122, .511), images, names)):
        ax = fig.add_axes([left, .504, .315, .36])
        heat = ax.imshow(image, vmin=0., vmax=high, extent=extent, origin="lower",
                         interpolation="nearest", cmap="inferno")
        ax.set_title(f"{'AB'[i]}    {name}", loc="left", color=INK, fontsize=12, weight="bold", pad=8)
        for color, width in (("#0c1d2f", 3.), ("#ffffff", 1.45)):
            ax.scatter([-column, column], [0., 0.], s=78, facecolors="none",
                       edgecolors=color, linewidths=width)
        ax.set_xticks([-100, -50, 0, 50, 100])
        ax.set_yticks([-100, -50, 0, 50, 100])
        ax.set_xlabel("x  [001]  (pm)", color=NOTE)
        ax.set_ylabel("y  [1, −1, 0]  (pm)", color=NOTE)
        ax.tick_params(colors=NOTE, length=0, pad=4, labelsize=9)
        ax.spines[:].set_visible(False)
    bar = fig.colorbar(heat, cax=fig.add_axes([.837, .504, .014, .36]))
    bar.outline.set_visible(False)
    bar.ax.set_ylabel("Detected electrons per pixel", color=NOTE, labelpad=8)
    bar.ax.tick_params(colors=NOTE, length=0, labelsize=9)
    bar.locator = MaxNLocator(nbins=7, integer=True)
    bar.update_ticks()


def _row(fig, x, images, names, column):
    ax = fig.add_axes([.081, .135, .386, .228])
    _clean(ax)
    ax.set_title("C    HAADF center row at y = 0", loc="left", color=INK, fontsize=12, weight="bold", pad=10)
    for location in (-column, column):
        ax.axvline(location, color="#98adbe", linestyle="--", linewidth=1.1)
    for i, (im, name) in enumerate(zip(images, (*names, "Prior optics"))):
        ax.plot(x, im[len(x)//2], ("o-", "s-", "--")[i], label=name, zorder=4-i,
                color=COLORS[i], linewidth=(1.8, 1.8, 1.4)[i], markersize=4, markerfacecolor="white")
    ax.set_xlim(x[0]-4, x[-1]+4)
    ax.set_ylim(0., 1.09*max(im[len(x)//2].max() for im in images))
    ax.set_xticks([-100, -50, 0, 50, 100])
    ax.set_ylabel("Detected electrons", color=NOTE)
    ax.set_xlabel("x  [001]  (pm)", color=NOTE)
    ax.tick_params(colors=NOTE, labelsize=9)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(.5, -.285), ncol=3, fontsize=9,
              handlelength=1.85, handletextpad=.5, columnspacing=1.1, labelcolor=INK)


def _halo(fig, audit):
    before, after = (audit[key]["wave"] for key in ("before", "after"))
    data = np.array([[wave["outer"][r]["current_pA"] for r in RADII] for wave in (before, after)])
    if not np.isfinite(data).all() or np.any(data[0] <= 0.) or np.any(data[1] < 0.):
        raise ValueError("Invalid outer current for relative comparison")
    changes = 100.*(data[1]/data[0]-1.)
    ax = fig.add_axes([.568, .135, .389, .228])
    _clean(ax)
    ax.set_title("D    Vacuum probe current outside radius r", loc="left",
                 fontsize=12, color=INK, weight="bold", pad=10)
    ax.axhline(0, color=NOTE, linewidth=1.)
    ax.bar(RADII, changes, width=.58, color=[COLORS[int(v < 0)] for v in changes])
    scale = max(1., np.max(abs(changes)))
    ax.set_ylim(min(0., changes.min())-.3*scale, max(0., changes.max())+.3*scale)
    for i, value in enumerate(changes):
        ax.annotate(f"{value:+.2f}" if abs(value) >= .005 else "0.00", (i, value),
                    xytext=(0, 5 if value >= 0 else -5), va="bottom" if value >= 0 else "top",
                    textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.set_xlabel("Radius r  (nm)", color=NOTE)
    ax.set_ylabel("Change from prior optics (%)", color=NOTE)
    ax.tick_params(colors=NOTE, labelsize=9)
    old, new = [wave["peak_outside_1nm"]["interpolated_pA_nm2"] for wave in (before, after)]
    fig.text(.568, .044, f"Peak beyond 1 nm     {old:.4f}  →  {new:.4f}  pA/nm²",
             color=INK, fontsize=10.5, weight="bold")


def draw(folder):
    destination = folder/"halo_comparison.png"
    if destination.exists():
        raise FileExistsError(destination)
    audit, x, images, meta = _read(folder)
    registration = meta.get("scan_registration")
    if registration is not None and registration["method"] != "vacuum-peak-v1":
        raise ValueError("Unrecognized scan registration method")
    names = ("Ray centroid", "Vacuum peak" if registration else "Ray centroid")
    column = meta["column_separation_nm"]*500.
    fig = Figure(figsize=(11.2, 8.4), dpi=145, facecolor="white")
    FigureCanvasAgg(fig)
    fig.text(.075, .948, "Normal   /   Si [110] HAADF and probe halo", color=INK, fontsize=20, weight="bold")
    fig.text(.076, .914, f"Scan origins at fixed optics    ·    {len(x)} × {len(x)} pixels    ·    "
             f"{x[1]-x[0]:.2f} pm step    ·    {meta['dwell_us']/1000.:g} ms dwell    ·    "
             f"{meta['sample_pA']:.3f} pA    ·    Si columns at ±{column:.2f} pm",
             color=NOTE, fontsize=10.5)
    _maps(fig, x, images[:2], names, column)
    _row(fig, x, images, names, column)
    _halo(fig, audit)
    groups = audit["wave_settings"]["modes"]
    fig.text(.5, .421, f"Circles and dashed guides mark Si columns.     "
             f"HAADF simulation uses {len(meta['modes'])} energy groups.     "
             f"Vacuum probe uses {groups} groups.", ha="center", color=NOTE, fontsize=9.5)
    fig.add_artist(Line2D(
        [.075, .958], [.409, .409], transform=fig.transFigure, color=GRID, linewidth=.9))
    with destination.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=fig.dpi)
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="The new check_100k directory")
    draw(parser.parse_args().folder)
