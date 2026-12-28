"""Map order 5–9 and threefold specimen displacements over the incident disk."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.large_angle_wave import _basis, _disk, _polynomial, _powers, _value
from temsim.fem.resources import limit_worker

if __package__:
    from .geometric_wave import _mean_map, _orders, _sha
else:
    from geometric_wave import _mean_map, _orders, _sha


def components(mapping, radii, theta):
    """Remove the full degree-four subspace and extract the complex ±3 modes."""
    points, area = _disk()
    positions = mapping[..., 2:]
    powers = _powers(4)
    root = np.sqrt(area[:, None])
    low = np.linalg.lstsq(root*_basis(points, powers), root*_value(positions, points), rcond=None)[0]
    z = radii[:, None]*np.exp(1j*theta)
    grid = np.column_stack([z.real.ravel(), z.imag.ravel()])
    values = _value(positions, grid)
    high = values-_value(_polynomial(low, powers), grid)
    mag = np.linalg.norm(high, axis=1).reshape(z.shape)
    radial = (values[:, 0]+1j*values[:, 1]).reshape(z.shape)*np.exp(-1j*theta)
    third = np.zeros_like(z)
    for m in (-3, 3):
        phase = np.exp(1j*m*theta)
        third += (radial*phase.conjugate()).mean(axis=1, keepdims=True)*phase
    return mag, third


def measure(folder, report):
    path = folder/"landings.npz"
    if _sha(path) != report["landings_sha256"]:
        raise ValueError("Arrival archive differs from the propagated beam")
    with np.load(path, allow_pickle=False) as data:
        mapping, _ = _mean_map(dict(data))
    metrics = _orders(mapping)
    disk, area = _disk()
    r = np.linalg.norm(disk[::64], axis=1)
    mag, third = components(mapping, r, np.arange(64)*(2*np.pi/64))
    for name, values in (("high_order_rms_nm", mag), ("threefold_rms_nm", third)):
        if not np.allclose([np.sqrt(area @ abs(values.ravel())**2), metrics[name]],
                           report["aberrations"][name], rtol=1.e-7, atol=1.e-12):
            raise ValueError("Displacement map and integrated RMS disagree")
    theta = np.linspace(0., 2*np.pi, 480, endpoint=False)
    high, third = components(mapping, (np.arange(240)+.5)/240., theta)
    return high*1.e3, third.real*1.e3


def draw(report, data, output):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Patch

    ink, muted = "#16334b", "#456075"
    colors = ("#984463", "#007b77")
    names = ("Previous coil FEM", "Geometric correction")
    if "outer_correction" in report["after"]:
        names = ("Geometric correction", "C83 and C90 correction")
    rows = [report[s]["aberrations"] for s in ("before", "after")]
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10.5, "text.color": ink,
                         "axes.labelcolor": ink, "xtick.color": muted, "ytick.color": muted})
    fig = plt.figure(figsize=(13, 8.1), facecolor="#fbfcfd")
    fig.text(.054, .93, "Large Angle   /   Geometric aberrations", fontsize=21, weight="bold")
    fig.text(.055, .883, "Mean-energy displacement at the specimen    ·    Equal area on the incident disk"
             "    ·    Horizontal and vertical axes follow the incident slopes", color=muted, fontsize=11.5)
    grids = fig.add_gridspec(2, 2, left=.059, right=.47, bottom=.117, top=.762, wspace=.18, hspace=.31)
    cmap = (LinearSegmentedColormap.from_list("displacement", ["#f1f8fc", "#77c4bd", "#137976", "#172f52"]),
            LinearSegmentedColormap.from_list("radial", ["#8c3159", "#fcfbf8", "#006d69"]))
    u = np.linspace(0., 1., 241)[:, None]*np.exp(1j*np.linspace(0., 2*np.pi, 481))
    for i, name in enumerate(("Orders 5–9   /   Magnitude (pm)", "Threefold   /   Radial component (pm)")):
        top = .807-.37*i
        fig.text(.055, top, name, weight="bold", fontsize=13)
        limit = np.ceil(max(np.abs(m[i]).max() for m in data))
        for j, field in enumerate(data):
            ax = fig.add_subplot(grids[i, j])
            ax.set_aspect("equal")
            ax.axis("off")
            mesh = ax.pcolormesh(u.real, u.imag, field[i], shading="flat", cmap=cmap[i],
                                 vmin=-limit if i else 0., vmax=limit)
            ax.add_patch(plt.Circle((0, 0), 1., fill=False, edgecolor="#aec1c8", lw=.65))
            ax.set_title(names[j], color=colors[j], fontsize=10.5, pad=5)
        cax = fig.add_axes([.477, .496-.359*i, .012, .231])
        fig.colorbar(mesh, cax=cax)
        cax.spines["outline"].set_visible(False)
    fig.text(.575, .807, "RMS displacement by order (pm)", weight="bold", fontsize=13)
    bars = fig.add_axes([.652, .186, .30, .523], facecolor="none")
    labels = [f"Order {n}" for n in range(5, 10)]+["Orders 5–9", "Threefold"]
    for i, field in enumerate(rows):
        values = [field["order_rms_nm"][str(n)]*1000 for n in range(5, 10)]
        values.extend(field[k]*1000 for k in ("high_order_rms_nm", "threefold_rms_nm"))
        bar = bars.barh(np.arange(len(values))+(i-.5)*.32, values, height=.255, color=colors[i])
        bars.bar_label(bar, fmt="%.2f", padding=4, fontsize=9, color=colors[i])
    bars.axhline(4.5, lw=1., color="#c3d4d9")
    bars.set_yticks(np.arange(len(labels)), labels)
    bars.set_xlim(0., bars.get_xlim()[1]*1.11)
    bars.invert_yaxis()
    bars.spines[:].set_visible(False)
    bars.set_axisbelow(True)
    bars.grid(axis="x", color="#dde7eb", linewidth=.7)
    bars.tick_params(length=0, pad=7)
    fig.legend(handles=[Patch(color=c, label=n) for c, n in zip(colors, names)],
               loc="upper left", bbox_to_anchor=(.567, .791), ncol=2, frameon=False, fontsize=10)
    fig.text(.055, .052, "The threefold maps show signed radial error. The threefold RMS includes both radial"
             " and tangential components across all orders.", color=muted)
    fig.savefig(output, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("comparison", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output file")
    limit_worker()
    report = json.loads(args.comparison.read_text(encoding="utf8"))
    if report["schema"] != "geometric-wave-comparison-v1" or report["before"]["source"] != report["after"]["source"]:
        raise ValueError("Require matched beams from geometric_wave.py")
    data = [measure(args.before, report["before"]), measure(args.after, report["after"])]
    draw(report, data, args.output)


if __name__ == "__main__":
    main()
