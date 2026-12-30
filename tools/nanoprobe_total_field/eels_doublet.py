"""Independent two-line calibration using a measured entrance distribution."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from temsim.fem.eels_joint import load_result
from temsim.fem.resources import limit_worker
from tools.nanoprobe_total_field.eels_refinement import instrument, measure


def evaluate(exposure, field, ids, shifts, *, fixed_remesh=False):
    """Track the assigned doublet through the physical unmodified survey setting."""
    r, a = exposure
    f, blade = instrument(r, field)
    if (not fixed_remesh and r["field"]["digest"] != f.meta["digest"]) or r["slit_ev"] is not None:
        raise ValueError("Supply two survey exposures from the same field")
    anchor = r["sensor"]["peak_ev"]
    out = []
    for shift in shifts:
        energies = a["energy_ev"][ids].copy()
        energies[::2] -= shift
        data, stats, extra = measure(r, a, f, blade, ids, energies, [anchor, anchor + shift])
        row = dict(
            n=len(ids),
            dispersion=r["dispersion_um_ev"],
            spacing_ev=shift,
            hits=stats["detected"],
            fwhm_ev=stats["fwhm_ev"],
            **stats["calibration"],
        )
        row.update(measured_maxima_ev=[float(data["loss_axis_ev"][i]) for i in row["channels"]])
        out.append((row, data["loss_axis_ev"], data["counts"], extra["readout_e"]))
        print(row, flush=True)
    return out


def render(output, cases):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained", sharey=True)
    fig.patch.set_facecolor("#071121")
    fig.suptitle("EELS     /     0.75 eV two-line calibration", color="white", fontsize=16, weight="bold")
    for ax, (row, x, counts, y) in zip(axes, cases):
        u = x - row["lines_ev"][0]
        ax.set_facecolor("#0b192d")
        ax.set_xlim(-0.85, 1.22)
        ax.set_ylim(-0.05, 1.44)
        ax.tick_params(colors="#b4c7dc")
        ax.grid(alpha=0.13)
        for sp in ax.spines.values():
            sp.set_color("#38506c")
        ax.plot(
            u, counts / y.max(), color="#42cee8", lw=0.85, alpha=0.65, drawstyle="steps-mid", label="Impacts"
        )
        ax.plot(u, y / y.max(), color="#ffba54", lw=1.8, label="Spread + read noise")
        for i in row["channels"]:
            ax.scatter(u[i], y[i] / y.max(), color="#ffba54", s=25)
        if len(row["channels"]) == 2:
            i, j = row["channels"]
            bottom = i + np.argmin(y[i : j + 1])
            cutoff = 0.2 * min(y[i], y[j]) / y.max()
            ax.hlines(cutoff, u[i], u[j], color="#ffffff", lw=1.2, linestyle="--", label="20% limit")
            ax.scatter(u[bottom], y[bottom] / y.max(), color="#ffffff", s=20, zorder=10)
            ax.text(
                0.94,
                0.92,
                f"Valley   {row['valley_ratios'][0]:.1%}",
                color="#fff",
                fontsize=11,
                ha="right",
                transform=ax.transAxes,
            )
        ax.set_title(
            f"{row['dispersion']:.0f} µm/eV    ·    {row['hits']:,} hits", fontsize=12, color="white", pad=10
        )
        ax.set_xlabel("Energy relative to zero-loss maximum (eV)", color="#e2edf8")
        ax.legend(facecolor="#0b192d", edgecolor="none", labelcolor="white", fontsize=9, loc="upper left")
    axes[0].set_ylabel("Signal relative to readout maximum", color="#e2edf8")
    fig.savefig(output / "doublet.png", dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("survey", "narrow", "field", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--n", type=int, default=120000)
    p.add_argument("--seed", type=int, default=8231)
    p.add_argument(
        "--fixed-remesh",
        action="store_true",
        help="Replay on a new mesh at fixed currents, blades and channel calibration",
    )
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new output directory")
    limit_worker()
    wide, narrow = load_result(args.survey), load_result(args.narrow)
    if wide[0]["field"]["digest"] != narrow[0]["field"]["digest"]:
        p.error("The reference runs must share their original 3D field")
    for key in ("energy_ev", "entrance", "loss_ev", "source_ids"):
        if not np.array_equal(wide[1][key], narrow[1][key]):
            raise ValueError("Unpaired EELS exposures")
    clean = np.flatnonzero(wide[1]["loss_ev"] == 0)
    if not (100 <= args.n <= len(clean)) or args.n % 2:
        p.error("Choose an even number of distinct zero-loss entrance IDs")
    ids = np.random.default_rng(args.seed).choice(clean, args.n, replace=False)
    options = dict(fixed_remesh=args.fixed_remesh)
    cases = evaluate(wide, args.field, ids, [0.75], **options) + evaluate(
        narrow, args.field, ids, [0.75], **options
    )
    # Reproduce the previous sample size with a lower spacing as a negative control.
    controls = evaluate(narrow, args.field, ids[:12000], [0.5, 0.75, 1.0], **options)
    dest = args.output
    dest.mkdir(parents=True)
    report = dict(
        seed=args.seed,
        field=wide[0]["field"]["digest"],
        cases=[q[0] for q in cases],
        controls=[q[0] for q in controls],
    )
    if args.fixed_remesh:
        from temsim.fem.eels_volume import read

        report["reference_field"] = report["field"]
        report["field"] = read(args.field)[0]["digest"]
    (dest / "doublet.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
    with (dest / "doublet.csv").open("w", encoding="utf8", newline="") as out:
        writer = csv.writer(out)
        writer.writerow(
            [
                "channel",
                "survey_eV",
                "survey_hits",
                "survey_readout_e",
                "narrow_eV",
                "narrow_hits",
                "narrow_readout_e",
            ]
        )
        writer.writerows(zip(range(len(cases[0][1])), *cases[0][1:], *cases[1][1:]))
    render(dest, cases)


if __name__ == "__main__":
    main()
