"""Plot the two measured wave fields and the separately counted Si [110] profiles."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from temsim.fem.detector_counts import audit_channels
from temsim.fem.profiles import load_profile

if __package__:
    from .dual_normal_wave import compare
    from .normal_wave import _sha
else:
    from dual_normal_wave import compare
    from normal_wave import _sha


def read(wave, scan):
    row = load_profile(wave/"report.json")
    detector = load_profile(scan/"resolution.json")
    if (_sha(wave/"wave.npz") != row["wave_sha256"]
            or _sha(scan/"si110.npz") != detector["scan_sha256"]
            or detector["source"]["field_sha256"] != row["field_sha256"]
            or audit_channels(scan)["counts"] != detector["audit"]["counts"]):
        raise ValueError("The wave or detector evidence does not match its field and archived counts")
    with np.load(wave/"wave.npz") as data:
        x, current = data["x_nm"], data["intensity_uA"]
        if (str(data["field_sha256"]) != row["field_sha256"]
                or str(data["landings_sha256"]) != row["landings_sha256"]
                or not np.isclose(current.sum()*1.e6, row["source"]["sample_pA"], atol=0., rtol=1.e-10)):
            raise ValueError("Wrong wave archive or integrated beam current")
    y = np.asarray(detector["line"]["line_counts"])
    sites = (np.arange(len(y))-len(y)//2)*detector["line"]["pitch_pm"]
    return row, x, current*1.e6/(x[1]-x[0])**2, sites, y


def plot(before, after, destination):
    from matplotlib import pyplot as plt
    from matplotlib.colors import LogNorm
    from matplotlib.ticker import StrMethodFormatter

    a, b = before[0], after[0]
    results = compare(a, b)
    if not np.array_equal(before[1], after[1]) or not np.array_equal(before[3], after[3]):
        raise ValueError("Use matching physical grids")
    fig = plt.figure(figsize=(12, 7.5), facecolor="white", layout="constrained")
    grid = fig.add_gridspec(2, 3, height_ratios=[1.05, 1], width_ratios=[1., 1., 1.48], wspace=.055, hspace=.08)
    plots = [fig.add_subplot(grid[0, i]) for i in range(2)]
    radial = fig.add_subplot(grid[0, 2])
    order = fig.add_subplot(grid[1, :2])
    line = fig.add_subplot(grid[1, 2])
    colors = ["#697a90", "#007f78"]
    names = ["Starting B", "Retuned B"]
    fig.suptitle("Normal  /  Dual-gap B      •      300 kV      •      100 µm C2 aperture", size=16, weight="bold")
    top = max(float(t[2].max()) for t in (before, after))
    for i, (row, x, density, sites, counts) in enumerate((before, after)):
        ax, c, name = plots[i], colors[i], names[i]
        cx, cy = row["wave"]["centroid_xy_nm"]
        step = x[1]-x[0]
        edge = np.array([x[0]-.5*step, x[-1]+.5*step])
        im = ax.imshow(density, origin="lower", cmap="inferno", norm=LogNorm(1., top),
                       extent=[*(edge-cx), *(edge-cy)], interpolation="nearest")
        ax.set(xlim=(-.65, .65), ylim=(-.65, .65), xlabel="x (nm)", ylabel="y (nm)" if not i else "")
        ax.set_title(name, color=c, weight="bold")
        if row["wave"].get("fwhm_nm"):
            size = results["after" if i else "before"]
            ax.text(.035, .965, f'D50 {size["d50_pm"]:.1f} pm    D95 {size["d95_pm"]:.1f} pm\n'
                    f'FWHM {size["fwhm_pm"]:.1f} pm', transform=ax.transAxes, va="top",
                    color="white", fontsize=8.5, bbox=dict(facecolor="#10111d", alpha=.78, edgecolor="none"))
        for key, style in (("d50_nm", "solid"), ("d95_nm", "dashed")):
            ax.add_patch(plt.Circle((0., 0.), .5*row["continuous"][key], edgecolor="white",
                                    linestyle=style, linewidth=1., fill=False))
        radius = np.hypot(x-cx, x[:, None]-cy)
        bins = np.floor(radius/.01).astype(int)
        total = np.bincount(bins.ravel(), weights=density.ravel())*step**2
        radial.semilogy(np.arange(len(total))*.01, total[::-1].cumsum()[::-1], color=c, label=name, lw=2)
        degrees = np.arange(1, 10)
        errors = [row["aberrations"]["order_rms_nm"][str(j)]*1.e3 for j in degrees]
        order.bar(degrees+.195*(2*i-1), errors, width=.37, color=c, label=name)
        line.plot(sites, counts, "o-" if i else "s--", color=c, ms=4, lw=1.8, label=name)
    fig.colorbar(im, ax=plots, shrink=.78, label="pA / nm²")
    radial.set(title="Wave current outside radius", xlim=(0, 2), ylim=(1, 1000),
               xlabel="Radius about centroid (nm)", ylabel="Current (pA)")
    radial.axvline(1., color="#9aabbb", ls=":", lw=1)
    radial.text(.96, .70, "Beyond 1 nm\n"
                f'{results["before"]["outside_1nm_pA"]:.3f} → {results["after"]["outside_1nm_pA"]:.3f} pA',
                transform=radial.transAxes, color="#34445d", ha="right", fontsize=9.5)
    order.set(title="Geometric residual by orthogonal order", xticks=degrees,
              xlabel="Polynomial order at mean energy", ylabel="RMS (pm)", yscale="log", ylim=(.005, 140))
    line.set(title="Si [110] HAADF  /  central row", xlabel="Scan position (pm)", ylabel="Electrons per dwell")
    line.set_ylim(0., 1.2*max(before[4].max(), after[4].max()))
    for pos in before[3][[len(before[3])//4, 3*(len(before[3])//4)]]:
        line.axvline(pos, color="#9aabbb", ls=":", lw=1)
    line.yaxis.set_major_formatter(StrMethodFormatter("{x:,.0f}"))
    for ax in (order, line, radial):
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#e3e8ed")
        ax.legend(frameon=False, fontsize=9, ncol=2, loc="upper right")
    fig.savefig(destination, dpi=165, bbox_inches="tight")
    plt.close(fig)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Starting wave directory")
    parser.add_argument("after", type=Path, help="Retuned wave directory")
    parser.add_argument("scans", type=Path, help="Detector audit parent with before and after directories")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Specify a fresh output image")
    print(plot(read(args.before, args.scans/"before"), read(args.after, args.scans/"after"), args.output))


if __name__ == "__main__":
    main()
