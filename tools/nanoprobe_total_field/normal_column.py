"""Reconstruct the paired installed FEM profiles and plot representative Normal paths."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.symmetry import trial_fields

if __package__:
    from .normal_wave import _positions, _sha
else:
    from normal_wave import _positions, _sha


def draw(root, seed=67981, *, previous=None, names=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    profile = load_profile(default_fem_profile())
    out = root/"analysis"
    out.mkdir(exist_ok=True)
    png, csv = out/"column.png", out/"axial.csv"
    if png.exists() or csv.exists():
        raise FileExistsError("Choose a clean column plot destination")
    fig, axes = plt.subplots(3, 1, figsize=(13, 8.7), sharex=True)
    fig.subplots_adjust(top=.82, bottom=.12, left=.085, right=.965, hspace=.46)
    ink, muted = "#152f44", "#476077"
    fig.text(.075, .933, "Nanoprobe Normal   /   Four column crossovers", fontsize=21,
             color=ink, weight="bold")
    fig.text(.075, .887, "300 kV     ·     Installed C1, C2 and objective     ·     100 µm C2 aperture     ·     Full energy spread",
             fontsize=12, color=muted)
    series = []
    if names is None:
        names = (("Relay reference", "Normal correction") if previous is None else
                 ("Prior Normal", "C50 and focus"))
    for side, ax, name, color in zip(("before", "after"), axes, names, ("#994361", "#007870")):
        folder = root/side/str(seed)
        if previous is not None and side == "before":
            folder = previous/"after"/str(seed)
        row = load_profile(folder/"result.json")
        plan = row["illumination"]
        field, diameter = trial_fields(profile, plan)
        if (diameter != 100. or row["paths_sha256"] != _sha(folder/"paths.npz")
                or "objective_field" in plan or plan["mode"] != "nano_probe"):
            raise ValueError("Inconsistent Normal field or display paths")
        with np.load(folder/"paths.npz", allow_pickle=False) as archive:
            z = archive["z_mm"]
            live = archive["groups"] == 3
            if not len(series):
                selected, axis = archive["source_ids"][live], z
            if (not np.array_equal(archive["source_ids"][live], selected)
                    or not np.array_equal(axis, z) or str(archive["field_sha"]) != row["field_sha256"]):
                raise ValueError("Unmatched source rays, planes or fields")
            x = archive["xy_mm"][live, :, 0]*1.e3
        waists = _positions(row)
        ax.set_title(name, color=color, weight="bold", loc="left", pad=9, fontsize=13)
        ax.plot(z, x.T, color=color, alpha=.32, lw=.64)
        ax.set_ylabel("x (µm)", color=ink)
        ax.set_ylim(-210, 210)
        ax.axvline(765, lw=1, color=muted, ls=":")
        ax.text(765, 174, " C2", color=muted, fontsize=10, va="center")
        for index, pos in enumerate(waists, 1):
            ax.axvline(pos, lw=1., ls="--", color="#c18942", alpha=.9)
            ax.text(pos, 175, f"{index}   {pos:.2f} mm", color=ink, va="center", ha="center", fontsize=10,
                    bbox=dict(facecolor="white", alpha=.94, edgecolor="none", pad=1.8))
        b = field["polar_field_T"][:, 0, 0, 2]
        if not series:
            series.append(field["z_m"]*1.e3)
        if not np.array_equal(series[0], field["z_m"]*1.e3):
            raise ValueError("Unmatched field grids")
        series.append(b)
        axes[2].plot(series[0], b, color=color, label=name, lw=1.65, ls="--" if side == "before" else "-")
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(color="#dee7ec", lw=.7)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0, pad=6, colors=muted)
        ax.axhline(0., color="#91a4b6", lw=.7, zorder=0)
        ax.set_xlim(450,1600)
    axes[2].set_title("Axial magnetic field", color=ink, loc="left", weight="bold", pad=8, fontsize=13)
    axes[2].legend(loc="lower left", ncol=2, frameon=False, labelcolor=ink)
    axes[2].set_ylabel("Bz (T)", color=ink)
    axes[2].set_xlabel("Distance from tip (mm)", color=ink, labelpad=6)
    fig.text(.077, .031, f"Paths show {len(selected)} matched arrivals from scramble {seed}.  "
             "Dashed markers use the full weighted 2D beam at each waist.  The gun crossover is separate.",
             fontsize=10, color=muted)
    fig.savefig(png, dpi=145)
    plt.close(fig)
    np.savetxt(csv, np.column_stack(series), delimiter=",", header="z_mm,reference_Bz_T,corrected_Bz_T",
               comments="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    draw(parser.parse_args().root)
