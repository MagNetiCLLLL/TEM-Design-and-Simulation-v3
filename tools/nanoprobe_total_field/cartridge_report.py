"""Plot the mounted OL and the matched open-beam displacement from fresh measurements."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

if __package__:
    from .image_chromatic_report import read, style
else:
    from image_chromatic_report import read, style

CASES = (("prior", "Prescribed trim", "#7c5282"), ("new", "Wound assembly", "#006974"))
MESHES = (("nominal", "Installed", "#006974"), ("fixed", "Finer, unchanged drives", "#be5628"),
          ("refit", "Finer, refitted", "#524995"))


def figure(title, labels):
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.0))
    fig.subplots_adjust(left=.094, right=.974, top=.827, bottom=.114, hspace=.57, wspace=.31)
    style(axes)
    for ax, label in zip(axes.flat, labels, strict=True):
        ax.set_title(label, weight="bold", loc="left", pad=9, fontsize=11)
    fig.text(.025, .94, title, fontsize=17, weight="bold", color="#143049")
    return fig, axes.flat


def save(fig, legend, note, file):
    fig.legend(*legend.get_legend_handles_labels(), loc="upper left", bbox_to_anchor=(.016, .927),
               frameon=False, ncol=3)
    fig.text(.025, .019, note, fontsize=9, color="#485764")
    fig.savefig(file, dpi=160, facecolor="white")
    plt.close(fig)


def fields(folder, audit, reverse):
    fig, (a, b, c, d) = figure("Normal B    /    Objective and reverse field",
                              ["On-axis field after the specimen", "Total increment relative to the bare OL",
                               "Upstream residual on two calibrated grids", "Sensitivity to the mesh and to retuning"])
    for key, label, color in CASES:
        obj = audit[key]["post_objective"]
        z = np.array(obj["z_mm"])-obj["z_mm"][0]
        a.plot(z, obj["after_t"], color=color, label=label, lw=1.85)
        b.plot(z, np.array(obj["after_t"])-obj["before_t"], color=color, lw=1.85)
    for ax in (a,b):
        ax.set(xlim=(0, 12), xlabel="Distance from specimen (mm)", ylabel="Axial field (T)")
    for key, label, color in MESHES:
        z = reverse[key+"_offset_mm"]
        field = reverse[key+"_combined_T"]*1.e6
        cut = (z >= -12.) & (z <= 0.)
        if key != "fixed":
            c.plot(z[cut], field[cut], label=label, color=color, lw=2,
                   ls="--" if key == "refit" else "-")
        d.semilogy(z[cut], abs(field[cut]), label=label, color=color, lw=1.7)
    for ax in (c,d):
        ax.set_xlabel("Distance upstream of specimen (mm, signed)")
        ax.legend(frameon=False, fontsize=8)
    c.set_ylabel("Additional Bz (µT)")
    d.set_ylabel("|Additional Bz| (µT)")
    save(fig, a, "Lower panels include the powered objective, passive steel, cartridge and relay. "
         "No transport window is applied to the reverse field.", folder/"objective.png")


def optics(folder, audit, pairs):
    fig, (a, b, c, d) = figure("Normal B    /    Imaging at 100,000×",
                              ["30 mrad on axis across 128 energy groups", "Energy-weighted angle sweep",
                               "30 mrad at two field positions", "Open beam at 29.75–30.25 mrad"])
    weights = pairs["current_uA"]
    for i, (key, label, color) in enumerate(CASES):
        row = audit[key]
        a.plot(np.array(audit["energy_eV"])-300000., row["energy_rms_pm"], label=label, color=color, lw=2)
        b.plot(row["angles_mrad"], row["angle_rms_pm"], marker="o", ms=3.5, color=color, lw=2)
        values = [row["axis_pm"], row["1.536"]["total_pm"], row["1.536"]["additional_pm"]]
        bars = c.bar(np.arange(3)+.33*(i-.5), values, .31, color=color)
        c.bar_label(bars, fmt="%.2f", fontsize=8, padding=3)
        err = abs(pairs[key+"_actual_pm"])
        order = np.argsort(err)
        d.step(err[order], 100*np.cumsum(weights[order])/weights.sum(), color=color, lw=1.85)
    c.set_xticks(np.arange(3), ["On axis", "1.536 nm total", "1.536 nm extra"])
    c.set_ylim(0, 1.14*c.get_ylim()[1])
    a.set_xlabel("Energy above 300 keV (eV)")
    b.set_xlabel("Semiangle (mrad)")
    for ax in (a,b,c):
        ax.set_ylabel("Object RMS (pm)")
    d.set(xlabel="Object displacement (pm)", ylabel="Enclosed current (%)", ylim=(0, 102))
    save(fig, a, f"The open-beam comparison uses the same {len(weights):,} IDs and ungrouped energies. "
         "The field increment subtracts a matched on-axis ray.", folder/"correction.png")


def main(folder):
    audit = read(folder/"correction.json")
    check = read(folder/"convergence.json")
    pair = read(folder/"paired-ring.json")
    if (audit["incident_landings_sha256"] != check["landings_sha256"]
            or pair["landings_sha256"] != check["landings_sha256"]
            or pair["new"]["joint_sha256"] != check["fields"][0]
            or audit["new"]["calibration"]["image_corrector"]["joint_sha256"] != check["fields"][0]
            or sha256((folder/"reverse.npz").read_bytes()).hexdigest() != check["reverse_sha256"]
            or sha256((folder/"paired-ring.npz").read_bytes()).hexdigest() != pair["sha256"]):
        raise ValueError("Beam, magnetic solve or measurement file mismatch")
    for name in ("objective.png","correction.png"):
        if (folder/name).exists():
            raise FileExistsError(folder/name)
    with np.load(folder/"reverse.npz") as data:
        fields(folder, audit, data)
    with np.load(folder/"paired-ring.npz") as data:
        optics(folder, audit, data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    main(parser.parse_args().folder)
