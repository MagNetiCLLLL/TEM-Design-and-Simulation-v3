"""Compare two verified Normal wave archives by radius and azimuth."""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

if __package__:
    from .normal_figures import COLORS, GRID, INK, NOTE, _clean
else:
    from normal_figures import COLORS, GRID, INK, NOTE, _clean


WIDTH = .025  # nm
SPLIT = 4


def _annuli(dx, dy, current, split=SPLIT):
    """Resolve the m=6 complex current in each annulus before taking magnitudes.

    Pixel areas are split uniformly. Whole-image current remains the common
    denominator, so the magnitudes can be summed without overweighting the tail.
    """
    pitch = dx[1]-dx[0]
    bins = int((np.hypot(abs(dx).max(), abs(dy).max())+pitch)/WIDTH)+1
    power = np.zeros(bins)
    sixth = np.zeros(bins, complex)
    offsets = pitch*((np.arange(split)+.5)/split-.5)
    # Bounded strips avoid constructing a 6144 × 6144 oversampled raster.
    for start in range(0, len(dy), 128):
        part = slice(start, start+128)
        mass = current[part].ravel()/(split*split)
        for x in offsets:
            u = dx+x
            for y in offsets:
                z = u+1j*(dy[part, None]+y)
                r = abs(z)
                ring = np.floor(r/WIDTH).astype(int).ravel()
                phase = (z/np.maximum(r, 1.e-30))**6
                values = mass*phase.ravel()
                power += np.bincount(ring, mass, minlength=bins)
                sixth.real += np.bincount(ring, values.real, minlength=bins)
                sixth.imag += np.bincount(ring, values.imag, minlength=bins)
    return power, sixth


def _peak(dx, dy, density):
    """Use the full sampled field outside 1 nm, including radii beyond 2 nm."""
    radius = np.hypot(dx, dy[:, None])
    mask = radius > 1.
    if not mask.any():
        raise ValueError("The wave grid does not extend beyond 1 nm")
    j, i = np.unravel_index(np.where(mask, density, -np.inf).argmax(), radius.shape)
    return dx[i], dy[j], radius[j, i], density[j, i]


@dataclass
class _Probe:
    dx: np.ndarray
    dy: np.ndarray
    density: np.ndarray
    power: np.ndarray
    sixth: np.ndarray
    peak: tuple
    outer: float


def _read(root):
    folder = Path(root)/"wave_after"
    report = json.loads((folder/"report.json").read_text(encoding="utf8"))
    path = folder/"wave.npz"
    if sha256(path.read_bytes()).hexdigest() != report["wave_sha256"]:
        raise ValueError(f"Intensity digest mismatch in {folder}")
    w = report["wave"]
    source = report["source"]
    with np.load(path, allow_pickle=False) as saved:
        x = saved["x_nm"]
        current = saved["intensity_uA"]*1.e6
        if (str(saved["field_sha256"]) != report["field_sha256"]
                or str(saved["landings_sha256"]) != report["landings_sha256"]
                or int(saved["modes"]) != w["modes"] or w["rays"] != source["sample"]
                or w["subdivisions"] != SPLIT):
            raise ValueError(f"Unexpected field, population or sampling in {folder}")
    if (x.ndim != 1 or len(x) < 3 or current.shape != (len(x), len(x))
            or not np.isfinite(current).all() or current.min() < 0. or current.sum() <= 0.
            or not np.isclose(current.sum(), source["sample_pA"], atol=0., rtol=1.e-10)
            or x[1] <= x[0] or not np.allclose(np.diff(x), w["pitch_nm"], atol=0., rtol=1.e-10)):
        raise ValueError(f"Unexpected wave raster or current in {folder}")
    cx, cy = w["centroid_xy_nm"]
    if not np.allclose([x @ current.sum(axis=k)/current.sum() for k in (0, 1)], [cx, cy], atol=1.e-10, rtol=0.):
        raise ValueError("Current centroid mismatch")
    dx, dy = x-cx, x-cy
    if min(-dx[0], -dy[0], dx[-1], dy[-1]) < 2.:
        raise ValueError("Both wave grids must cover the full 2 nm disk")
    density = current/w["pitch_nm"]**2
    peak = _peak(dx, dy, density)
    power, sixth = _annuli(dx, dy, current)
    if (not np.isclose(peak[3], w["tails"]["1.00"]["peak_pA_nm2"], rtol=1.e-9, atol=0.)
            or not np.isclose(power.sum(), current.sum(), rtol=1.e-10, atol=0.)
            or abs(abs(sixth).sum()/current.sum()-w["split_sixth_harmonic_fraction"]) > 1.e-9):
        raise ValueError(f"Sixth harmonic, annular current or outer peak mismatch in {folder}")
    probe = _Probe(dx, dy, density, power, sixth, peak, report["continuous"]["outer"]["1.00"]["current_pA"])
    channels = [(m["mode_id"], m["energy_eV"], m["current_uA"]) for m in w["mode_diagnostics"]]
    return probe, source, channels, x


def _save_table(path, probes):
    """Complex coefficients and total current use pA. Contributions use fractions."""
    with path.open("x", newline="", encoding="utf8") as f:
        writer = csv.writer(f)
        labels = ("current_pA", "cos6_pA", "sin6_pA", "sixfold_fraction_of_total")
        writer.writerow(["inner_nm", "outer_nm"]+[f"{tag}_{k}" for tag in ("previous", "new") for k in labels])
        for i in range(max(len(v.power) for v in probes)):
            values = []
            for v in probes:
                power, sixth = (v.power[i], v.sixth[i]) if i < len(v.power) else (0., 0j)
                values.extend([power, sixth.real, sixth.imag, abs(sixth)/v.power.sum()])
            writer.writerow([f"{WIDTH*i:.3f}", f"{WIDTH*(i+1):.3f}", *values])


def _plot(plt, probes, source, modes):
    from matplotlib.colors import LogNorm
    from matplotlib.lines import Line2D
    from matplotlib.ticker import FuncFormatter, MaxNLocator

    names = ("Prior Normal", "New Normal")
    fig = plt.figure(figsize=(13.6, 11.6), facecolor="white")
    fig.text(.077, .947, "Normal    /    Sixfold intensity and the outer halo", fontsize=21, weight="bold")
    fig.text(.078, .911, f'{source["sample"]:,} matched arrivals     ·     {source["sample_pA"]:.3f} pA'
             f'     ·     {modes} energy groups     ·     1–2 nm maps on a common logarithmic scale',
             color=NOTE, fontsize=11.5)
    top = fig.add_gridspec(1, 3, left=.08, right=.908, bottom=.447, top=.834,
                           width_ratios=(1., 1., .045), wspace=.15)
    mx = max(p.peak[-1] for p in probes)
    norm = LogNorm(mx/500., mx, clip=True)
    for i, p in enumerate(probes):
        ax = fig.add_subplot(top[i])
        ax.set_title(names[i], loc="left", pad=11, color=COLORS[i], weight="bold", fontsize=15)
        ax.set_title(f"Beyond 1 nm    {p.outer:.5f} pA", loc="right", pad=11, color=NOTE, fontsize=10.5)
        radius = np.hypot(p.dx, p.dy[:, None])
        density = np.ma.masked_where((radius <= 1.) | (radius > 2.), p.density)
        h = (p.dx[1]-p.dx[0])*.5
        bounds = [p.dx[0]-h, p.dx[-1]+h, p.dy[0]-h, p.dy[-1]+h]
        img = ax.imshow(density, extent=bounds, origin="lower", interpolation="antialiased",
                        cmap="magma", norm=norm)
        ax.set(xlim=(-2.03, 2.03), ylim=(-2.03, 2.03), xticks=range(-2, 3), yticks=range(-2, 3),
               xlabel="x from centroid (nm)")
        if not i:
            ax.set_ylabel("y from centroid (nm)")
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0)
        x, y, r, peak = p.peak
        if r <= 2.:
            ax.plot(x, y, marker="o", mfc="none", mec=INK, ms=13., mew=3.)
            ax.plot(x, y, marker="o", mfc="none", mec="#57edff", ms=13., mew=1.8)
        for z, label, size, emphasis in ((.34, "Peak beyond 1 nm", 10., "normal"),
                                         (.03, f"{peak:.5f}", 18., "bold"),
                                         (-.20, "pA/nm²", 10., "normal"),
                                         (-.44, f"r = {r:.4f} nm", 10., "normal")):
            ax.text(0., z, label, ha="center", va="center", fontsize=size, weight=emphasis,
                    color=INK if emphasis == "bold" else NOTE)
    bar = fig.colorbar(img, cax=fig.add_subplot(top[2]))
    bar.set_label("Current density (pA/nm²)", labelpad=10)
    levels = (np.array([1., 2., 5.])*10.**np.arange(-8, 5)[:, None]).ravel()
    bar.set_ticks([v for v in levels if norm.vmin <= v <= norm.vmax])
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    bar.ax.minorticks_off()

    fig.text(.077, .351, "Sixth harmonic by 25 pm annulus", weight="bold", fontsize=15)
    fig.text(.078, .319, "Each annulus contributes the magnitude of its sixth angular Fourier component, "
             "divided by the entire beam current.", color=NOTE, fontsize=10.5)
    lower = fig.add_gridspec(1, 2, left=.093, right=.953, bottom=.115, top=.284, wspace=.24)
    left, right = [fig.add_subplot(cell) for cell in lower]
    edges = np.arange(81)*WIDTH
    handles = []
    for i, p in enumerate(probes):
        harmonic = abs(p.sixth)/p.power.sum()
        x = edges[:20]+WIDTH*(.3+.4*i)
        left.bar(x, 100*harmonic[:20], width=WIDTH*.38, color=COLORS[i])
        style = ("--", "-")[i]
        right.stairs(1.e6*harmonic[20:80], edges[20:], baseline=None, lw=2.1, color=COLORS[i], ls=style)
        handles.append(Line2D([], [], color=COLORS[i], lw=2.7, ls=style,
                             label=f"{names[i]}    {harmonic.sum()*100:.4f}%"))
    fig.legend(handles=handles, loc="center right", bbox_to_anchor=(.958, .357), frameon=False,
               handlelength=2.7, ncol=2, fontsize=10.5, title="Total over all radii", title_fontsize=10.)
    for ax in (left, right):
        _clean(ax)
        ax.set_xlabel("Radius from centroid (nm)", labelpad=6)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
    left.set(xlim=(0., .5), xticks=np.arange(6)/10., ylabel="Contribution (% of current)")
    right.set(xlim=(.5, 2.), xticks=np.arange(.5, 2.01, .25), ylabel="Contribution (ppm of current)")
    right.set_ylim(bottom=0.)
    right.axvline(1., color=NOTE, ls=":", lw=1.2)
    fig.text(.077, .043, "Harmonics use 4 × 4 subpixels. Cyan circles locate the strongest pixel beyond "
             "1 nm if it lies inside the maps. Outer currents use continuous disk integrals.", color=NOTE, fontsize=10.)
    return fig


def draw(root, previous):
    """Compare a new Normal excitation with its predecessor at the same beam current."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder = Path(root)/"analysis"
    path, table = folder/"sixfold.png", folder/"sixfold.csv"
    if path.exists() or table.exists():
        raise FileExistsError("Provide a destination without existing sixfold outputs")
    a, source, channels, axis = _read(previous)
    b, new, modes, other = _read(root)
    if source != new or channels != modes or not np.array_equal(axis, other):
        raise ValueError("Require identical incident populations, energy groups and image grids")
    folder.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": INK,
                         "axes.edgecolor": GRID, "axes.labelcolor": INK, "axes.titlecolor": INK,
                         "xtick.color": NOTE, "ytick.color": NOTE}):
        fig = _plot(plt, (a, b), source, len(channels))
        try:
            fig.savefig(path, dpi=150)
        finally:
            plt.close(fig)
    _save_table(table, (a, b))
    return path, table


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("previous", type=Path)
    args = parser.parse_args()
    print(draw(args.root, args.previous))
