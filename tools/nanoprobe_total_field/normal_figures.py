"""Plot matched Normal FEM wave probes and separate geometric and intensity errors."""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np


NAMES = ("Relay reference", "Normal correction")
COLORS = ("#98435e", "#007870")
INK, NOTE, GRID = "#172f47", "#435d73", "#d5e2ea"


def _inputs(root, previous=None):
    data = json.loads((root / "analysis/comparison.json").read_text(encoding="utf8"))
    rows = [data[side] for side in ("before", "after")]
    waves = [row["wave"] for row in rows]
    a, b = (row["source"] for row in rows)
    if (a["count"] != b["count"] or a["sample"] != b["sample"]
            or not np.isclose(a["sample_pA"], b["sample_pA"], rtol=1.e-10, atol=0.)
            or waves[0]["modes"] != waves[1]["modes"]
            or waves[0]["tails"].keys() != waves[1]["tails"].keys()):
        raise ValueError("Require matching launch and arrival counts, current, channels and radial cuts")
    images = []
    for side, row, w in zip(("before", "after"), rows, waves):
        path = root / f"wave_{side}/wave.npz"
        if previous is not None and side == "before":
            path = previous / "wave_after/wave.npz"
        if "wave_sha256" in row and sha256(path.read_bytes()).hexdigest() != row["wave_sha256"]:
            raise ValueError(f"The {side} intensity archive has changed")
        with np.load(path, allow_pickle=False) as saved:
            x, im = saved["x_nm"], saved["intensity_uA"]
        if (x.ndim != 1 or len(x) < 3 or im.shape != (len(x), len(x))
                or not np.all(np.isfinite(x)) or not np.all(np.isfinite(im))
                or x[1] <= x[0] or not np.allclose(np.diff(x), x[1]-x[0], rtol=1.e-9, atol=0.)
                or not np.isclose(im.sum()*1.e6, a["sample_pA"], rtol=1.e-9, atol=0.)
                or not np.allclose([x @ im.sum(axis=i)/im.sum() for i in (0, 1)],
                                   w["centroid_xy_nm"], rtol=0., atol=1.e-9)):
            raise ValueError(f"Invalid {side} wave grid, current or centroid")
        if images and not np.array_equal(x, images[0][0]):
            raise ValueError("Both wave grids must be identical")
        images.append((x, im))
    return rows, waves, images


def _header(fig, title, summary):
    fig.text(.071, .944, title, fontsize=21, weight="bold")
    fig.text(.072, .902, summary, color=NOTE, fontsize=11.5)


def _clean(ax):
    ax.tick_params(length=0, pad=6)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis="y", color=GRID, linewidth=.8)


def _profiles(axs, x, image, w, index, names=NAMES):
    """Radial diagnostics include every cell, even outside the cropped image."""
    cx, cy = w["centroid_xy_nm"]
    radius = np.hypot(x-cx, (x-cy)[:, None])
    pitch = x[1]-x[0]
    dr = pitch/2.
    bins = np.floor(radius.ravel()/dr).astype(int)
    charge = np.bincount(bins, weights=image.ravel())/image.sum()
    edges = np.arange(len(charge)+1)*dr
    enclosed = np.r_[0., np.cumsum(charge)]
    outside = np.r_[np.cumsum(charge[::-1])[::-1], 0.]
    # Use a cumulative maximum, so the curve and table use the same physical cut.
    density = np.zeros_like(charge)
    np.maximum.at(density, bins, image.ravel()*(1.e6/pitch**2))
    peak = np.maximum.accumulate(density[::-1])[::-1]
    color = COLORS[index]
    line = dict(color=color, lw=2.15, ls=((0, (4, 2)), "-")[index], zorder=3-index)
    axs[0].plot(2*edges, enclosed, label=names[index], **line)
    limits = [d["radius_nm"] for d in w["tails"].values()]
    span = (edges[:-1] > min(limits)) & (edges[:-1] < max(limits))
    for ax, series, key in zip(axs[1:], (outside[:-1], peak), ("fraction", "peak_pA_nm2")):
        ends = [d[key] for d in sorted(w["tails"].values(), key=lambda d: d["radius_nm"])]
        ax.plot(np.r_[min(limits), edges[:-1][span], max(limits)],
                np.r_[ends[0], series[span], ends[-1]], **line)
    marker = dict(color=color, s=(74, 38)[index], zorder=4+index,
                  edgecolor="white", linewidth=.9, marker=("o", "D")[index])
    axs[0].scatter([w["d50_nm"], w["d95_nm"]], [.5, .95], **marker)
    for ax, metric in zip(axs[1:], ("fraction", "peak_pA_nm2")):
        cuts = w["tails"].values()
        ax.scatter([d["radius_nm"] for d in cuts], [d[metric] for d in cuts], **marker)


def _probe(plt, rows, waves, images, names=NAMES):
    from matplotlib.colors import LogNorm
    from matplotlib.patches import Circle
    from matplotlib.ticker import FuncFormatter, MaxNLocator, PercentFormatter

    fig = plt.figure(figsize=(13.2, 10.6), facecolor="white")
    source = rows[0]["source"]
    _header(fig, "Normal    /    Probe at the specimen",
            f'{source["count"]:,} angular launch samples     ·     {source["sample"]:,} matched arrivals'
            f'     ·     {source["sample_pA"]:.3f} pA     ·     {waves[0]["modes"]} energy groups')
    grid = fig.add_gridspec(2, 1, height_ratios=(2.16, 1.), hspace=.47,
                           left=.075, right=.914, top=.825, bottom=.114)
    top = grid[0].subgridspec(1, 3, width_ratios=(1., 1., .047), wspace=.19)
    axs = [fig.add_subplot(cell) for cell in grid[1].subgridspec(1, 3, wspace=.35)]
    pitch = images[0][0][1]-images[0][0][0]
    high = max(im.max() for _, im in images)*1.e6/pitch**2
    norm = LogNorm(high*1.e-6, high, clip=True)
    width = max(w["d95_nm"] for w in waves)
    tick = max(.5, np.ceil(width/.5)*.25)
    ticks = np.arange(-2, 3)*tick
    for i, (w, (x, image)) in enumerate(zip(waves, images)):
        ax = fig.add_subplot(top[i])
        bounds = np.tile([x[0]-pitch/2, x[-1]+pitch/2], 2)-np.repeat(w["centroid_xy_nm"], 2)
        view = ax.imshow(image*1.e6/pitch**2, extent=bounds, origin="lower",
                         cmap="magma", norm=norm, interpolation="nearest")
        ax.set_title(names[i], loc="left", color=COLORS[i], pad=10, weight="bold", fontsize=15)
        ax.set_title(f'α95   {w["alpha95_mrad"]:.2f} mrad', loc="right", color=NOTE, pad=10, fontsize=11)
        for key, style in (("d50_nm", "-"), ("d95_nm", (0, (5, 3)))):
            ax.add_patch(Circle((0., 0.), w[key]/2, ec="#cfebff", fc="none", lw=1.25, ls=style))
        for pos, key, label, align in ((.04, "d50_nm", "D50", "left"), (.96, "d95_nm", "D95", "right")):
            ax.text(pos, .96, f"{label}   {1000*w[key]:.2f} pm", ha=align, va="top",
                    color="white", transform=ax.transAxes, fontsize=11.5, weight="bold")
        ax.set(xlim=(-2.08*tick, 2.08*tick), ylim=(-2.08*tick, 2.08*tick), xticks=ticks,
               yticks=ticks, xlabel="x from centroid (nm)")
        if i == 0:
            ax.set_ylabel("y from centroid (nm)")
        _profiles(axs, x, image, w, i, names)
    bar = fig.colorbar(view, cax=fig.add_subplot(top[2]))
    bar.set_label("Current density (pA/nm²)", labelpad=9)
    for ax, title in zip(axs, ("Enclosed current", "Current outside radius", "Peak outside radius (pA/nm²)")):
        _clean(ax)
        ax.set_title(title, loc="left", weight="bold", fontsize=12.2, pad=12)
    axs[0].set(xlim=(0., max(.6, 1.23*width)), xlabel="Diameter (nm)", ylim=(0., 1.04),
               yticks=[0., .25, .5, .75, .95])
    axs[0].yaxis.set_major_formatter(PercentFormatter(xmax=1., decimals=0))
    axs[0].xaxis.set_major_locator(MaxNLocator(nbins=5))
    axs[0].legend(loc="lower right", frameon=False, fontsize=9.5)
    cuts = sorted(d["radius_nm"] for d in waves[0]["tails"].values())
    for ax, metric, factor, suffix in ((axs[1], "fraction", 100., "%"), (axs[2], "peak_pA_nm2", 1., "")):
        vals = [d[metric] for w in waves for d in w["tails"].values()]
        ax.set(xlim=(cuts[0]-.035, cuts[-1]+.035), xticks=cuts, xlabel="Radius (nm)",
               yscale="log", ylim=(min(vals)*.73, max(vals)*1.42))
        ax.minorticks_off()
        steps = np.ravel(10.**np.arange(-9, 8)[:, None]*[1., 2., 5.])/factor
        marks = steps[(steps > ax.get_ylim()[0]) & (steps < ax.get_ylim()[1])]
        ax.set_yticks(marks[::max(1, int(np.ceil(len(marks)/6)))])
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _, f=factor, s=suffix: f"{v*f:g}{s}"))
    fig.text(.072, .035, "Both maps use the same logarithmic scale. Circles enclose 50% (solid) and 95% (dashed) "
             "of the full current. Points mark the measured cuts.", color=NOTE, fontsize=10.)
    return fig


def _metrics(plt, rows, waves, names=NAMES):
    from matplotlib.patches import Patch, Rectangle

    fig = plt.figure(figsize=(13.2, 9.45), facecolor="white")
    _header(fig, "Normal    /    Geometric errors and outer sidelobes",
            "Geometric RMS is measured at mean energy. The probe harmonics and outer current include the full energy spread.")
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(COLORS, names)],
               loc="upper left", bbox_to_anchor=(.063, .885), frameon=False, ncol=2, fontsize=11.)
    geom = [r["aberrations"] for r in rows]
    orders = np.array([[g["order_rms_nm"][str(n)] for n in range(5, 10)] for g in geom])*1000.
    rms = np.array([[g["threefold_rms_nm"], g["sixfold_rms_nm"]] for g in geom])*1000.
    harmonics = np.array([[w["third_harmonic_fraction"], w["sixth_harmonic_fraction"]] for w in waves])*100.
    grid = fig.add_gridspec(1, 3, left=.097, right=.952, top=.735, bottom=.517,
                           width_ratios=(1.63, 1., 1.), wspace=.34)
    for cell, title, vals, labels in zip(grid,
            ("Geometric RMS per order (pm)", "Symmetry RMS (pm)", "Probe harmonics (%)"),
            (orders, rms, harmonics),
            (["5", "6", "7", "8", "9"], ["Threefold", "Sixfold"], ["Third", "Sixth"])):
        ax = fig.add_subplot(cell)
        _clean(ax)
        ax.set_title(title, pad=14, fontsize=12.2, weight="bold", loc="left")
        ind = np.arange(len(labels))
        ax.set_xticks(ind, labels)
        # A log scale keeps the highest orders visible when their RMS is very small.
        if vals is orders and vals.min() > 0. and vals.max() > 30.*vals.min():
            ax.set_yscale("log")
            ax.set_ylim(vals.min()*.28, vals.max()*3.6)
            ax.minorticks_off()
            ax.vlines(ind, vals.min(axis=0), vals.max(axis=0), colors=GRID, lw=4.)
            for i, color in enumerate(COLORS):
                ax.scatter(ind, vals[i], color=color, s=(89, 45)[i],
                           marker=("o", "D")[i], edgecolor="white", zorder=4+i)
                for j, value in enumerate(vals[i]):
                    above = value > vals[1-i, j] or (value == vals[1-i, j] and i == 0)
                    ax.annotate(f"{value:.3g}", (j, value), xytext=(0, 7 if above else -7),
                                textcoords="offset points", va="bottom" if above else "top",
                                ha="center", color=color, fontsize=9.5)
            ax.set_xlim(-.45, len(labels)-.55)
        else:
            ax.set_ylim(0, vals.max()*1.21)
            for i, color in enumerate(COLORS):
                bars = ax.bar(ind+(i-.5)*.38, vals[i], width=.344, color=color)
                ax.bar_label(bars, labels=[f"{v:.3g}" for v in vals[i]],
                             padding=4, color=color, fontsize=9.5)
    total = [1000.*g["high_order_rms_nm"] for g in geom]
    fig.text(.098, .449, f"Combined RMS for orders 5–9     {total[0]:.2f}  →  {total[1]:.2f} pm",
             fontsize=11., weight="bold")
    fig.text(.071, .36, "Current and strongest peak beyond each radius", fontsize=15., weight="bold")
    ax = fig.add_axes([.07, .085, .882, .245])
    ax.axis("off")
    ax.set(xlim=(0., 1.), ylim=(0., 1.))
    keys = sorted(waves[0]["tails"], key=float)
    height = 1./(len(keys)+1)
    xpos = [.013, .142, .342, .51, .699, .867]
    for x, title in zip(xpos, ("Radius (nm)", "Current (pA)", "Current change", "Share of total",
                               "Peak (pA/nm²)", "Peak change")):
        ax.text(x, 1.-height/2, title, color=NOTE, weight="bold", fontsize=10.5, va="center")
    for i, key in enumerate(keys):
        a, b = [w["tails"][key] for w in waves]
        y = 1.-(1.5+i)*height
        if not i % 2:
            ax.add_patch(Rectangle((0., y-height*.5), 1., height, color="#f0f5f8", lw=0))
        ax.text(xpos[0], y, f'{a["radius_nm"]:.2f}', va="center", fontsize=11.)
        for x, metric, fmt, dx in zip((xpos[1], xpos[3], xpos[4]), ("current_pA", "fraction", "peak_pA_nm2"),
                                      (".4f", ".3%", ".4g"), (.075, .074, .069)):
            ax.text(x+dx-.015, y, format(a[metric], fmt), color=COLORS[0], va="center", ha="right", fontsize=11.)
            ax.text(x+dx, y, "→", color=NOTE, va="center", ha="center", fontsize=12.)
            ax.text(x+dx+.015, y, format(b[metric], fmt), color=COLORS[1], va="center", fontsize=11.)
        for col, metric in ((2, "current_pA"), (5, "peak_pA_nm2")):
            change = b[metric]/a[metric]-1.
            ax.text(xpos[col], y, f"{change:+.2%}", weight="bold", va="center", fontsize=11.)
    fig.text(.072, .034, "Each cut is measured from the current centroid to pixel centers. "
             "Outer regions overlap. Peaks are absolute current densities.", color=NOTE, fontsize=10.)
    return fig


def draw_comparison(root, *, previous=None, names=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if names is None:
        names = NAMES if previous is None else ("Prior Normal", "C50 and focus")
    paths = [root / "analysis" / name for name in ("comparison.png", "metrics.png")]
    if any(path.exists() for path in paths):
        raise FileExistsError("Use an analysis directory without existing figures")
    rows, waves, images = _inputs(root, previous)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": NOTE, "ytick.color": NOTE}):
        for path, draw in zip(paths, (lambda: _probe(plt, rows, waves, images, names),
                                     lambda: _metrics(plt, rows, waves, names))):
            fig = draw()
            fig.savefig(path, dpi=150)
            plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    draw_comparison(parser.parse_args().root)
