"""Plot the measured hybrid probe and the two Si [110] scan models from one report."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def plot(probe, report, output):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle

    data = json.loads(report.read_text(encoding="utf-8"))
    mode = data["representative_mode"]
    if (data["schema"] != "abtem-fem-probe-check-v1" or not mode or not mode.get("si110")
            or mode["probe_sha256"] != hashlib.sha256(probe.read_bytes()).hexdigest()):
        raise ValueError("The Si [110] report must identify this exact probe snapshot")
    with np.load(probe, allow_pickle=False) as archive:
        x, q = archive["x_nm"] * 1.e3, archive["q_inv_nm"]
        intensity, far = archive["intensity"], archive["far_field"]
        meta = json.loads(str(archive["metadata_json"]))
    wave = meta["wave"]
    line = mode["si110"]
    projected = line["projected_ensemble"]
    modes = wave["mode_diagnostics"]
    wavelength = np.average([row["wavelength_nm"] for row in modes], weights=[row["current_uA"] for row in modes])
    angles = 1000. * wavelength * q
    ink, muted, teal, copper = "#102a43", "#405972", "#007d80", "#a84816"
    fig = Figure(figsize=(12, 10), facecolor="white")
    FigureCanvasAgg(fig)
    selection = meta["beam_selection"]
    band = selection.get("passband_eV")
    optics = f"Ideal {band[1] - band[0]:.2f} eV slit" if band else "Full source bandwidth"
    if selection.get("phase_order"):
        optics += " and ideal C2 phase plate"
    fig.text(.074, .949, "Specimen probe and Si [110] line scans", size=21, weight="bold", color=ink)
    fig.text(.074, .916, f"{mode['representative_energy_eV']/1e3:.0f} keV    /    "
             f"{optics}    /    {wave['sample_pA']:.2f} pA at the specimen",
             size=11.5, color=muted)
    fig.add_artist(plt_line(.074, .938, .894, "#b4c6d5"))
    left, right = .074, .551

    def heading(x0, y, name, caption):
        fig.text(x0, y, name, color=ink, size=13.5, weight="bold")
        fig.text(x0, y - .024, caption, color=muted, size=10.4)

    def map_image(x0, grid, values, limit, unit, color, low, high, label):
        ax = fig.add_axes([x0 + .037, .510, .249, .299])
        dx = (grid[1] - grid[0]) / 2.
        extent = [grid[0] - dx, grid[-1] + dx] * 2
        image = ax.imshow(values, origin="lower", extent=extent, interpolation="nearest",
                          cmap=color, vmin=low, vmax=high)
        ax.set(xlim=(-limit, limit), ylim=(-limit, limit))
        for coord in ("x", "y"):
            symbol = coord if unit == "pm" else f"$\\lambda q_{coord}$"
            getattr(ax, f"set_{coord}label")(symbol + " (" + unit + ")", color=ink)
        ax.tick_params(colors=muted, labelsize=9)
        cb = fig.colorbar(image, cax=fig.add_axes([x0 + .301, .510, .012, .299]))
        cb.set_label(label, color=ink)
        cb.ax.tick_params(labelsize=9, colors=muted)
        return ax

    heading(left, .858, "A    Incident intensity", f"Full ensemble   ·   Median FWHM {1.e3*wave['fwhm_nm']:.2f} pm")
    heading(right, .858, "B    Angular spectrum", f"Full ensemble   ·   95% of power within {wave['alpha95_mrad']:.2f} mrad")
    a = map_image(left, x, 10*np.log10(np.maximum(intensity / intensity.max(), 1.e-4)),
                  132., "pm", "magma", -40., 0., "Intensity relative to peak (dB)")
    a.contour(x, x, intensity / intensity.max(), levels=[.5], colors="white", linewidths=1.)
    a.text(.035, .95, "Half-maximum contour", transform=a.transAxes, va="top", color="white", size=9)
    b = map_image(right, angles, far / far.max(), 37., "mrad", "viridis", 0., 1., "Power relative to peak")
    center = 1000. * np.array(wave["angular_axis_xyz"][:2])
    b.add_patch(Circle(center, 1000. * np.sin(wave["alpha95_mrad"] / 1000.),
                       color="white", fill=False, linewidth=1.4, linestyle="--"))
    b.text(.035, .95, "95% power circle", transform=b.transAxes, va="top", color="white", size=9)
    low, high = line["detector_mrad"]
    heading(left, .414, "C    Elastic multislice", f"One coherent mode   ·   {low:g}–{high:g} mrad annulus")
    heading(right, .414, "D    Projected point scatterers", "Full ensemble   ·   Equal scattering weight per Si atom")

    def scan(x0, record, y, label, color):
        ax = fig.add_axes([x0, .158, .388, .204])
        xx = np.array(record["x_nm"]) * 1000.
        ax.grid(axis="y", color="#dce5eb", linewidth=.75)
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines[["left", "bottom"]].set_color("#a4b9ca")
        for pos in (-500. * line["column_separation_nm"], 500. * line["column_separation_nm"]):
            ax.axvline(pos, color=muted, ls=":", lw=1.15)
        ax.plot(xx, y, "-o", lw=2., ms=4.5, color=color)
        ax.set(xlim=(-145, 145), ylim=(-.025*max(y), 1.12*max(y)), xticks=[-136, -68, 0, 68, 136])
        ax.set_xlabel("Position along [001] (pm)", color=ink)
        ax.set_ylabel(label, color=ink)
        ax.tick_params(colors=muted, labelsize=9)
        dip = record["midpoint_dip_relative_to_weaker_column"]
        if dip is not None:
            ax.text(.5, .77, f"Midpoint dip\n{dip:.2%}", ha="center", va="center", transform=ax.transAxes,
                    size=10.5, color=color, weight="bold")

    scan(left, line, 100*np.array(line["signal_fraction"]), "Incident power (%)", copper)
    scan(right, projected, projected["summed_density_per_nm2"], "Summed density (nm⁻²)", teal)
    fig.add_artist(plt_line(.074, .938, .090, "#b4c6d5"))
    fig.text(.074, .058, f"Static Si [110]   ·   {line['thickness_nm']:.3f} nm thick   ·   "
             f"Dotted lines mark the two columns, {line['column_separation_nm']*1000:.2f} pm apart.", color=ink, size=10.5)
    fig.text(.074, .032, "The spectral circle measures containment. The physical aperture edge and imaging resolution remain unverified.",
             color=muted, size=10.)
    with output.open("xb") as stream:
        fig.savefig(stream, format="png", dpi=180)


def plt_line(start, stop, height, color):
    from matplotlib.lines import Line2D
    return Line2D([start, stop], [height, height], lw=.8, color=color)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("probe", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("output", type=Path)
    options = parser.parse_args()
    plot(options.probe, options.report, options.output)
