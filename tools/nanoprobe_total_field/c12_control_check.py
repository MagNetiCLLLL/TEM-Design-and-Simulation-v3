"""Check two independent Microprobe adjustments on the same original winding assembly."""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import read_lenses, set_lenses
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.relay import reference
from temsim.fem.window_study import WindowStudy


def check_steps(profile, plans):
    baseline = plans[0]
    keys = ("count", "seed", "foil_diameter_um", "effective_source_mm", "reference")
    rows = []
    for p in plans:
        if (p["geometry"] != "installed" or p.get("split") is not None or p["mode"] != "micro_probe"
                or not p["round_only"] or p["reference"] != reference(profile)
                or any(p[key] != baseline[key] for key in keys)):
            raise ValueError("Require three installed Microprobe runs at identical beam and aperture settings")
        fit = p["coupled"]
        history = fit["beam_iterations"]
        amps = [p["lenses_A"][k] for k in ("C1", "C2")]
        if (history[-1]["measured_mm"] != fit["achieved_mm"] or history[-1]["currents_a"] != amps
                or read_lenses(p["current_A"]) != p["lenses_A"]):
            raise ValueError("Inconsistent final beam iteration")
        rows.append(dict(requested_mm=[fit["spot_mm"], fit["second_mm"]], achieved_mm=fit["achieved_mm"],
                         currents_A=amps, beam_iterations=history, field_sha256=p["field_sha256"]))
    target = np.array([r["requested_mm"] for r in rows])
    measured = np.array([r["achieved_mm"] for r in rows])
    steps = target[1:]-target[0]
    if (not np.isfinite([target, measured]).all() or np.any(steps.diagonal() == 0.)
            or steps[0, 1] != 0. or steps[1, 0] != 0.):
        raise ValueError("Expected baseline, first-only and second-only target changes")
    actual = measured[1:]-measured[0]
    tolerance = np.array([.003, .1])
    if np.any(abs(measured-target) >= tolerance) or np.any(abs(actual-steps) >= tolerance):
        raise ValueError("Image positioning or crosstalk outside the design tolerances")
    return dict(schema="installed-c12-controls-v1", **{k:baseline[k] for k in keys},
                scope="Interpolated current-weighted RMS minima upstream of the C2 foil. Same launch population.",
                tolerance_mm=tolerance.tolist(), runs=rows, requested_changes_mm=steps.tolist(),
                measured_changes_mm=actual.tolist(), held_waist_drift_mm=[actual[0, 1], actual[1, 0]])


def plot_response(profile, result, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    table = load_bore_table(profile, "column")
    study = WindowStudy(profile, table)
    z = table["z_m"]*1.e3
    mask = (z >= 510.) & (z <= 590.)
    zero = dict.fromkeys(study.currents, 0.)
    b1, b2 = [study.axial(set_lenses(zero, {name: 1.}))[mask] for name in ("C1", "C2")]
    z = z[mask]
    ratio = b1@b2/(b2@b2)
    weak = b1-ratio*b2
    fig, axes = plt.subplots(2, 2, figsize=(10.6, 6.4), layout="constrained")
    blue, red, teal = "#20559a", "#bc4c22", "#008473"
    for ax in axes.flat:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", alpha=.17)
        ax.axvspan(540., 560., color="#668398", alpha=.09, lw=0)
        ax.set_xlim(510., 590.)
        ax.set_xlabel("Distance from tip (mm)")
    ax, residual = axes[0]
    ax.plot(z, 1.e3*b1, label="C1", color=blue)
    ax.plot(z, 1.e3*b2, label="C2", color=red, ls="--")
    ax.set(title="Unit winding fields", ylabel="Axial field (mT / A)")
    ax.legend(frameon=False)
    residual.axhline(0., lw=.7, color="0.6")
    residual.plot(z, 1.e6*weak, color=teal)
    residual.set(title=f"Residual at +1 A C1 and {-ratio:.5f} A C2", ylabel="Axial field (µT)")
    currents = np.array([r["currents_A"] for r in result["runs"]])
    fields = currents @ np.stack([b1, b2])
    axes[1, 0].plot(z, fields[0], color=blue)
    axes[1, 0].set(title="Microprobe at the two reference waists", ylabel="Axial field (T)")
    for i, color, style in ((0, red, "-"), (1, teal, "--")):
        delta = result["requested_changes_mm"][i][i]
        axes[1, 1].plot(z, (fields[i+1]-fields[0])*1.e3, color=color, ls=style,
                         label=f"Waist {i+1}   {delta:+g} mm")
    axes[1, 1].set(title="Field change from each control", ylabel="Change in axial field (mT)")
    axes[1, 1].legend(frameon=False, fontsize=9)
    fig.suptitle("Installed C1 and C2    /    Shared 540–560 mm gap", fontsize=15)
    fig.savefig(output, dpi=145)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("proposals", type=Path, nargs=3, help="Baseline, first step and second step proposal files")
    args = parser.parse_args()
    profile = load_profile(default_fem_profile())
    result = check_steps(profile, [load_profile(p) for p in args.proposals])
    if args.output.exists() or args.output.with_suffix(".png").exists():
        parser.error("Choose unused output filenames")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    plot_response(profile, result, args.output.with_suffix(".png"))
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    print(result["measured_changes_mm"])


if __name__ == "__main__":
    main()
