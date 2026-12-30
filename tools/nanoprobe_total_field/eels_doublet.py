"""Independent two-line calibration using a measured entrance distribution."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem.eels_joint import load_result
from temsim.fem.eels_response import restore
from temsim.fem.eels_sensor import _comb, _peaks, sensor
from temsim.fem.resources import limit_worker
from tools.nanoprobe_total_field.eels_refinement import instrument, measure


def supported(exposure, spacing):
    """Require both nominal maxima to lie on calibrated channels of this strip."""
    report, arrays = exposure
    anchor = report["sensor"]["peak_ev"]
    active = arrays["loss_axis_ev"][arrays["calibrated"]]
    return bool(anchor is not None and len(active) and active[0] <= anchor < anchor + spacing <= active[-1])


def evaluate(exposure, field, ids, shifts, *, fixed_remesh=False):
    """Track the assigned doublet through the physical unmodified survey setting."""
    r, a = exposure
    f, blade = instrument(r, field)
    if (not fixed_remesh and r["field"]["digest"] != f.meta["digest"]) or r["slit_ev"] is not None:
        raise ValueError("Supply two survey exposures from the same field")
    anchor = r["sensor"]["peak_ev"]
    out = []
    for shift in shifts:
        if not supported(exposure, shift):
            raise ValueError("Expected doublet maximum lies outside the calibrated strip")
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
        row.update(
            measured_maxima_ev=[float(data["loss_axis_ev"][i]) for i in row["channels"]],
            raw_calibration=stats["raw_calibration"],
            significant_maxima_ev=[q["loss_ev"] for q in stats["peaks"]],
        )
        out.append((row, data["loss_axis_ev"], data["counts"], extra["readout_e"]))
        print(row, flush=True)
    return out


def render(output, cases):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained", sharey=True)
    fig.patch.set_facecolor("#071121")
    spacing = cases[0][0]["spacing_ev"]
    fig.suptitle(
        f"EELS     /     {spacing:g} eV two-line calibration", color="white", fontsize=16, weight="bold"
    )
    for ax, (row, x, counts, y) in zip(axes, cases):
        u = x - row["lines_ev"][0]
        ax.set_facecolor("#0b192d")
        ax.set_xlim(-0.85, spacing + 0.47)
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
        if row["valley_ratios"]:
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


def _zero_readout(exposure, ids, seed):
    """Reread the original unshifted detector impacts under an independent noise draw."""
    r, a = exposure
    data = {key: a[key][ids] for key in ("detector_x_mm", "detector_y_mm", "pixel")}
    pixels = data["pixel"]
    good = pixels[pixels >= 0]
    data.update(
        loss_axis_ev=a["loss_axis_ev"],
        calibrated=a["calibrated"],
        counts=np.bincount(good, minlength=r["pixels"]),
    )
    stats, extra = sensor(dict(r, detected=len(good), emitted=len(ids)), data, seed=seed)
    return stats, extra["readout_e"]


def response_check(dest, exposure, ids, ref_ids, case):
    """Compare to an unshifted control with a disjoint zero-loss reference."""
    if np.intersect1d(ids, ref_ids).size:
        raise ValueError("EELS response and test IDs overlap")
    row, axis, _, observed = case
    ref, kernel = _zero_readout(exposure, ref_ids, 1250)
    blank, control = _zero_readout(exposure, ids, 1251)
    if ref["peak_ev"] is None or blank["peak_ev"] is None:
        raise ValueError("Unmeasurable response or single-line control")
    summary = dict(
        method="Richardson-Lucy, disjoint reference, 0.01 eV bins, +/-1 eV support, Gaussian sigma one bin per iteration",
        reference_hits=ref["detected"],
        reference_seed=ref["seed"],
        reference_launches_sha256=hashlib.sha256(
            exposure[1]["source_ids"][ref_ids].astype("<i8").tobytes()
        ).hexdigest(),
        control_hits=blank["detected"],
        control_seed=blank["seed"],
        iterations=16,
        checks=[],
    )
    for k in (8, 16, 24):
        x, raw, line, y = restore(axis, observed, kernel, iterations=k)
        _, single, _, z = restore(axis, control, kernel, iterations=k)
        good = np.ones(len(x), bool)
        peaks, control_peaks = (_peaks(x, t, good, 0.0) for t in (y, z))
        check = _comb(peaks, row["lines_ev"], y)
        check.update(
            iterations=k,
            peaks_ev=[p["loss_ev"] for p in peaks],
            relative_heights=[p["height"] / float(y.max()) for p in peaks],
            single_ev=[p["loss_ev"] for p in control_peaks],
            single_relative_heights=[p["height"] / float(z.max()) for p in control_peaks],
        )
        summary["checks"].append(check)
        if k == summary["iterations"]:
            np.savetxt(
                dest / "response.csv",
                np.column_stack((x, line, single, z, raw, y)),
                delimiter=",",
                header="eV,reference_e,single_e,single_estimate,doublet_e,doublet_estimate",
                comments="",
            )
            _plot_response(dest, x, single, z, raw, y, k)
    return summary


def _plot_response(dest, x, single, z, raw, y, k):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4), layout="constrained", sharey=True)
    fig.patch.set_facecolor("#071121")
    fig.suptitle(
        "EELS     /     Independent zero-loss response correction", color="white", fontsize=16, weight="bold"
    )
    for ax, signal, estimate, title in zip(
        axes, [single, raw], [z, y], ["Single-line control", "Two-line test"]
    ):
        ax.set_facecolor("#0b192d")
        ax.set_xlim(-0.9, 1.25)
        ax.set_ylim(-0.05, 1.3)
        ax.tick_params(colors="#b4c7dc")
        ax.grid(alpha=0.13)
        ax.plot(x, signal / signal.max(), color="#ffba54", label="Detector readout, 10 meV bins")
        ax.plot(x, estimate / estimate.max(), color="#42cee8", lw=2, label=f"Estimate, {k} iterations")
        ax.set_title(title, color="white", pad=10)
        ax.set_xlabel("Calibrated loss (eV)", color="#e2edf8")
        ax.legend(facecolor="#0b192d", edgecolor="none", labelcolor="white", loc="upper left")
    axes[0].set_ylabel("Relative to each maximum", color="#e2edf8")
    fig.savefig(dest / "response.png", dpi=155)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("survey", "narrow", "field", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--n", type=int, default=120000)
    p.add_argument("--seed", type=int, default=8231)
    p.add_argument("--spacing-ev", type=float, default=0.75)
    p.add_argument(
        "--response-count", type=int, default=0, help="Distinct unshifted zero-loss reference histories"
    )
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
    if not 0 < args.spacing_ev <= 2 or not 0 <= args.response_count <= len(clean) - args.n:
        p.error("Choose a positive spacing up to 2 eV and enough disjoint zero-loss IDs")
    if args.response_count and args.fixed_remesh:
        p.error("Use the original fixed mesh for the measured response")
    if not (100 <= args.n <= len(clean)) or args.n % 2:
        p.error("Choose an even number of distinct zero-loss entrance IDs")
    rng = np.random.default_rng(args.seed)
    ids = rng.choice(clean, args.n, replace=False)
    options = dict(fixed_remesh=args.fixed_remesh)
    cases = evaluate(wide, args.field, ids, [args.spacing_ev], **options) + evaluate(
        narrow, args.field, ids, [args.spacing_ev], **options
    )
    # Reproduce the previous sample size with a lower spacing as a negative control.
    spacings = [0.35, 0.5, 0.75, 1.0]
    controls = evaluate(
        narrow, args.field, ids[:12000], [s for s in spacings if supported(narrow, s)], **options
    )
    dest = args.output
    dest.mkdir(parents=True)
    report = dict(
        seed=args.seed,
        launches_sha256=hashlib.sha256(wide[1]["source_ids"][ids].astype("<i8").tobytes()).hexdigest(),
        field=wide[0]["field"]["digest"],
        cases=[q[0] for q in cases],
        controls=[q[0] for q in controls],
        outside_strip_ev=[s for s in spacings if not supported(narrow, s)],
    )
    if args.response_count:
        ref_ids = rng.choice(np.setdiff1d(clean, ids), args.response_count, replace=False)
        report["response"] = response_check(dest, narrow, ids, ref_ids, cases[1])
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
