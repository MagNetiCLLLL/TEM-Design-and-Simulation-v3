"""Render the paired native readouts and capture complete Qt workbench views."""

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.physics.cold_feg_sampling import METHOD


def comparison(source, dest, *, spread_title="Original gun energy spread"):
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import FuncFormatter

    result = json.loads((source / "comparison.json").read_text(encoding="utf8"))
    data = np.genfromtxt(source / "channels.csv", names=True, delimiter=",")
    x = data["ev"]
    navy, grey, cyan, orange = "#152e43", "#4e6477", "#006c88", "#ae4814"
    with mpl.rc_context({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": grey, "xtick.color": grey, "ytick.color": grey,
                         "text.color": navy, "axes.edgecolor": "#b7c7d2"}):
        fig, axs = plt.subplots(1, 2, figsize=(14.8, 6.15), dpi=155)
        fig.subplots_adjust(left=.078, right=.977, bottom=.23, top=.70, wspace=.235)
        fig.text(.045, .903, "Vacuum zero-loss response", weight="bold", size=22)
        fig.text(.045, .842, f"Normal B    /    {result['launch_count']:,} gun launches    /    "
                 f"{result['input_count']:,} object-plane rays    /    13,280 µm/eV    /    22 µm guard", color=grey)
        for ax, name, title, colour, unit, factor in zip(
            axs, ["mono", "spread"], ["Monoenergetic at the object plane", spread_title],
            [cyan, orange], ["meV", "eV"], [1e3, 1],
        ):
            values = data[name + "_readout_e"]
            raw = data[name + "_counts"]
            summary = result[name]["readout"]
            i = int(np.argmax(values))
            ax.set_title(title, loc="left", fontsize=14, color=colour, fontweight="bold", pad=23)
            ax.text(0, 1.017, f"{int(raw.sum()):,} hits    ·    Local FWHM {summary['fwhm_ev'] * 1000:.3f} meV"
                    f"    ·    Half-height span {summary['outer_ev'] * 1000:.3f} meV", transform=ax.transAxes, size=10)
            ax.grid(axis="y", color="#dfe7ed", linewidth=.85)
            ax.set_axisbelow(True)
            ax.fill_between(x * factor, raw, color="#a1b8c9", step="mid", alpha=.5, label="Raw hits")
            ax.plot(x * factor, values, color=colour, lw=1.6 if name == "mono" else 1.0,
                    marker="o" if name == "mono" else None, markersize=3, label="PSF + read noise")
            if name == "mono":
                extent = max(.018, 3.5 * summary["fwhm_ev"])
                ax.set_xlim((x[i] - extent) * factor, (x[i] + extent) * factor)
                ax.legend(loc="upper left", frameon=False, fontsize=9.5, handlelength=1.7)
            else:
                ax.set_xlim(x[0], x[-1])
                ax.legend(loc="upper left", frameon=False, fontsize=9.5)
            half = .5 * values[i]
            above = np.flatnonzero(values >= half)
            ax.plot(x[above[[0, -1]]] * factor, [half, half], ls="--", lw=1.5, color=navy)
            ax.set_ylim(-raw.max() * .012, raw.max() * 1.09)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
            ax.set_ylabel("Electrons per channel")
            ax.set_xlabel(f"Reference − kinetic energy ({unit})")
        fig.text(.045, .092, "Dashed lines connect the outermost half-height channels. Local FWHM uses the nearest interpolated crossings.", fontsize=10, color=grey)
        fig.text(.045, .049, "Each panel uses its own axis scales. Both show the native channels with the same detector response and noise realization.", fontsize=10, color=grey)
        fig.savefig(dest / "comparison.png", facecolor="white")
        plt.close(fig)


def screenshots(runs, dest):
    from PySide6.QtCore import Qt
    from temsim.app import create_application
    from temsim.gui.eels_column import EELSColumnDialog

    app = create_application([])
    print("Qt platform", app.platformName())

    def grab(ui, name):
        for _ in range(10):
            app.processEvents()
        if not ui.grab().save(str(dest / (name + ".png"))):
            raise OSError(name)

    for mode in ("mono", "spread", "mid", "wide"):
        if mode in ("mid", "wide") and not (runs / mode).is_dir():
            continue
        ui = EELSColumnDialog()
        ui.setAttribute(Qt.WA_DontShowOnScreen)
        ui.resize(1920, 1080)
        ui.show()
        folder = runs / mode
        if not ui.open_result(folder):
            raise ValueError(ui.intro.text())
        report = json.loads((folder / "result.json").read_text(encoding="utf8"))
        print(ui.status.text(), ui.metrics.text(), ui.rays.summary.text(), flush=True)
        mono = mode == "mono"
        if (
            ("--mono" in ui.arguments()) != mono or "--vacuum" not in ui.arguments()
            or ("--cold-feg" in ui.arguments()) != (report["column"]["source_sampling"]["method"] == METHOD)
            or ui.emitted.currentData() != report["column"]["emitted"]
            or ui.dispersion.currentData() != report["target_um_ev"]
            or ui.rays.extent <= report["column"]["entrance_z_mm"]
        ):
            raise ValueError("Wrong beam or incomplete path")
        ui.tabs.setCurrentIndex(0)
        for expand, label in ((False, "linear"), (True, "expanded")):
            ui.rays.expand.setChecked(expand)
            app.processEvents()
            lo, hi = ui.rays.plot.viewRange()[0]
            if lo > 0 or hi < ui.rays.extent:
                raise ValueError("Cropped full-column diagram")
            grab(ui, mode + "-" + label)
        ui.tabs.setCurrentIndex(1)
        print(ui.spectrum.readout.text(), flush=True)
        if (
            int(ui.spectrum.lines[0][0].yData.sum()) != report["detected"]
            or ui.spectrum.plot.getAxis("bottom").scale != (1000 if mono else 1)
        ):
            raise ValueError("Wrong native channel counts or display scale")
        grab(ui, mode + "-spectrum")
        ui.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", type=Path)
    p.add_argument("measurements", type=Path)
    p.add_argument("output", type=Path)
    opts = p.parse_args()
    opts.output.mkdir(exist_ok=True, parents=True)
    info = json.loads((opts.runs / "spread/result.json").read_text(encoding="utf8"))
    if info["column"]["source_sampling"]["method"] == METHOD:
        comparison(opts.measurements, opts.output, spread_title="Cold FEG   /   Young energy distribution")
    else:
        comparison(opts.measurements, opts.output)
    screenshots(opts.runs, opts.output)
