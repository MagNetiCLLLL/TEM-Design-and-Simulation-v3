"""Compare two objective currents through focus in the Normal FEM column."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .normal_figures import COLORS, GRID, INK, NOTE, _clean
else:
    from normal_figures import COLORS, GRID, INK, NOTE, _clean


def _read(case):
    """Retain the measured rows, with distance relative to this scan's target."""
    rows = sorted(case["rows"], key=lambda r: r["dz_nm"])
    z = np.asarray([r["dz_nm"] for r in rows], float)-case["center_nm"]
    center = np.flatnonzero(np.isclose(z, 0., rtol=0., atol=1.e-7))
    if (len(center) != 1 or not np.isfinite(z).all() or np.any(np.diff(z) <= 0.)
            or z[0] > -100.+1.e-7 or z[-1] < 100.-1.e-7):
        raise ValueError("Provide distinct measurements at the scan center and across ±100 nm")
    # Keep all dimensional quantities in nm until the display units are selected.
    values = []
    for row in rows:
        a = row["aberrations"]
        polar = a["polar"]["fits"]["9"]["terms"]
        values.append([*(polar[k]["value_nm"] for k in ("C10", "C30", "C50")),
                       *(a["order_rms_nm"][k] for k in ("6", "7", "8")),
                       a["threefold_rms_nm"], a["sixfold_rms_nm"],
                       row["ray"]["d50_nm"], row["ray"]["d95_nm"]])
    v = np.asarray(values, float).T
    if not np.isfinite(v).all() or np.any(v[3:] < 0.) or np.any(v[-1] < v[-2]):
        raise ValueError("Invalid geometric diameter, RMS or fitted coefficient")
    return z, v, int(center[0])


def _scale(span):
    """Choose SI units for a small variation without rounding the absolute value."""
    units = ((1.e6, "mm"), (1.e3, "µm"), (1., "nm"), (1.e-3, "pm"), (1.e-6, "fm"))
    return next((unit for unit in units if span >= unit[0]), units[-1])


def _number(x, places):
    return f"{x:.{places}f}".replace("-", "−")


def _centers(ax, values, units, *, y=1.075, label="Center"):
    size, name = units
    a, b = values/size
    # Retain enough precision to distinguish the two centers even for C50.
    gap = abs(b-a)
    places = int(np.clip(2-np.floor(np.log10(gap)), 3, 9)) if gap else 4
    ax.text(0., y, label, transform=ax.transAxes, color=NOTE, fontsize=9.6, va="center")
    for x, value, color, align in ((.486, a, COLORS[0], "right"), (.586, b, COLORS[1], "left")):
        ax.text(x, y, _number(value, places), transform=ax.transAxes, color=color,
                fontsize=9.6, ha=align, va="center")
    ax.text(.536, y, "→", transform=ax.transAxes, color=NOTE, ha="center", va="center", fontsize=10.)
    ax.text(1., y, name, transform=ax.transAxes, color=NOTE, ha="right", va="center", fontsize=9.6)


def _plot(plt, cases, scans):
    from matplotlib.lines import Line2D
    from matplotlib.ticker import MaxNLocator, ScalarFormatter

    fig = plt.figure(figsize=(14., 12.45), facecolor="white")
    fig.text(.067, .952, "Normal    /    Objective focus scan", fontsize=21, weight="bold")
    fig.text(.068, .916, "Each scan spans ±100 nm around its measured minimum RMS radius. "
             "Positive distances are downstream.", color=NOTE, fontsize=11.5)
    lines = []
    for i, case in enumerate(cases):
        name = ("Reference", "Shifted")[i]
        center = float(case["center_nm"])
        location = f"{center:+g}" if center else "0"
        title = f'{name}     {location} nm     ·     {_number(case["ol_A"], 8)} A'
        lines.append(Line2D([], [], color=COLORS[i], lw=2.3, ls=((0, (4, 3)), "-")[i],
                            marker=("o", "D")[i], markersize=5.5, label=title))
    fig.legend(handles=lines, loc="upper left", bbox_to_anchor=(.060, .901), frameon=False,
               handlelength=3.2, ncol=2, columnspacing=3., fontsize=11.)
    fig.text(.068, .839, "Colored numbers show each reading at its own RMS focus. "
             "The Δ plots subtract the reference value at the original RMS focus.", fontsize=10.5, color=NOTE)
    grid = fig.add_gridspec(3, 3, left=.073, right=.965, top=.753, bottom=.108,
                           wspace=.285, hspace=.895)
    names = ("Defocus C10", "C30", "C50", "Order 6 RMS", "Order 7 RMS", "Order 8 RMS",
             "Threefold RMS", "Sixfold RMS", "Geometric diameters")
    center_units = [(1., "nm"), (1.e3, "µm"), (1.e6, "mm")]+[(1.e-3, "pm")]*7
    centers = np.column_stack([y[:, idx] for _, y, idx in scans])
    difference = centers[2, 1]-centers[2, 0]
    scale, unit = _scale(abs(difference))
    delta = f"{difference/scale:+.4g}".replace("-", "−")
    fig.text(.965, .882, f"C50 center change    {delta} {unit}", fontsize=11., weight="bold", ha="right")
    for k, (name, cell) in enumerate(zip(names, grid)):
        ax = fig.add_subplot(cell)
        _clean(ax)
        ax.set(xlim=(-100., 100.), xticks=np.arange(-100, 101, 50))
        ax.axvline(0., lw=.9, color=GRID, zorder=0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=4, min_n_ticks=3))
        ax.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))
        reference, scale, unit = 0., 1., "nm"
        if 1 <= k <= 7:
            reference = centers[k, 0]
            span = max(abs(y[k]-reference).max() for _, y, _ in scans)
            scale, unit = _scale(span)
            name = "Δ " + name
        if k == 8:
            _centers(ax, centers[8], center_units[8], y=1.18, label="D50")
            _centers(ax, centers[9], center_units[9], label="D95")
        else:
            _centers(ax, centers[k], center_units[k])
        ax.text(0., 1.27 if k == 8 else 1.17, f"{name} ({unit})", color=INK,
                fontsize=12.8, weight="bold", va="bottom", transform=ax.transAxes)
        for j in ((8, 9) if k == 8 else (k,)):
            for i, (z, values, idx) in enumerate(scans):
                ordinate = (values[j]-reference)/scale
                # Dashed over solid keeps both settings visible when they coincide.
                ax.plot(z, ordinate, color=COLORS[i], ls=((0, (4, 3)), "-")[i],
                        lw=2., zorder=3-i)
                ax.scatter([z[idx]], [ordinate[idx]], color=COLORS[i], s=(76, 42)[i],
                           marker=("o", "D")[i], edgecolor="white", lw=.75, zorder=4+i)
        ax.margins(y=.145)
        if k == 8:
            for j, label in ((8, "D50"), (9, "D95")):
                z, values, _ = scans[1]
                x = 78.
                ax.annotate(label, (x, np.interp(x, z, values[j])),
                            xytext=(0, -13) if j == 8 else (-10, 7),
                            textcoords="offset points", ha="left" if j == 8 else "right", fontsize=9., color=INK,
                            bbox=dict(fc="white", ec="none", alpha=.88, pad=1.))
    fig.text(.515, .057, "Distance from the measured RMS focus (nm)", fontsize=11., ha="center")
    fig.text(.068, .019, "Coefficients use the ninth-order polar fit at mean energy. RMS values describe "
             "geometric displacement. Ray diameters include the full energy spread.", fontsize=9.7, color=NOTE)
    return fig


def draw(root):
    """Load analysis/focus.json and save the paired through-focus figure once."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(root)/"analysis"
    path = folder/"focus.png"
    if path.exists():
        raise FileExistsError(path)
    data = json.loads((folder/"focus.json").read_text(encoding="utf8"))
    cases = [data[key] for key in ("reference", "shifted")]
    scans = [_read(case) for case in cases]
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10., "text.color": INK,
                         "axes.labelcolor": INK, "axes.edgecolor": GRID, "xtick.color": NOTE,
                         "ytick.color": NOTE}):
        fig = _plot(plt, cases, scans)
        fig.savefig(path, dpi=150)
        plt.close(fig)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    print(draw(parser.parse_args().root))
