"""Decompose fixed-exit Cc by the axial support of the energy derivative.

Each block varies the kinetic-energy argument in a single interval and
passes the position and slopes on unchanged at its boundaries. The sum
of these partial derivatives recovers the global energy perturbation.
The fields stay on throughout. The partial derivatives describe regions
of the full column. The operating instrument has no imposed energy jumps.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import effective_source_mm, restrict_aperture
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.paths import bundled_root
from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fem_inner_batch import trace_batch
from temsim.physics.joint_fem_column import column_inputs

if __package__:
    from .cc_measure import ENERGY_EV, _paraxial, _pencil
    from .large_angle_aperture import incident
else:
    from cc_measure import ENERGY_EV, _paraxial, _pencil
    from large_angle_aperture import incident


def _partition(z, cuts_mm=(860., 1050., 1237.2, 1512.5, 1560.)):
    cuts = [0] + [int(np.argmin(abs(z*1000.-mm))) for mm in cuts_mm] + [len(z)-1]
    if np.any(np.diff(cuts) <= 0):
        raise ValueError("Require ordered nonempty axial sections")
    return np.array(cuts)


def _block_offsets(count):
    # Last row is the control with all intervals perturbed together.
    selection = np.vstack([np.eye(count), np.ones(count)])
    return selection[:, :, None]*np.array([-.25, -.125, 0., .125, .25])


def _measure(profile, mesh, plan, pencil, exits):
    from temsim.fem.objective_grid import refine_mesh
    mesh = refine_mesh(mesh, plan.get("objective_field"))
    field, diameter = trial_fields(profile, plan)
    rings = load_profile(input_file(profile, "electrodes"))["request"]["rings"]
    foil, = [ring for ring in rings if ring["key"] == "condenser_aperture_2"]
    grid = dict(mesh, radius=mesh["radius"].copy())
    restrict_aperture(grid, foil, diameter)
    _, _, magnetic, scales, electric, radial, factor, polar = column_inputs(grid, field, exits[:0])
    if not polar or np.any(electric):
        raise ValueError("Section sensitivities require a magnetic column with constant kinetic energy")
    inner = inner_coefficients(magnetic)
    z = grid["z"]
    cuts = _partition(z)
    count = len(cuts)-1
    offsets = _block_offsets(count)
    prototype = pencil.reshape(-1, 4)
    states = np.tile(prototype, (5*(count+1), 1))
    for j, (left, right) in enumerate(zip(cuts, cuts[1:])):
        nodes = slice(2*left, 2*right+1)
        energies = ENERGY_EV+np.repeat(offsets[:, j, :].ravel(), len(prototype))
        states, loss, _ = trace_batch(states, energies, z[left:right+1], grid["radius"][left:right],
                                      np.array([0, right-left]), magnetic[nodes], scales, electric[nodes],
                                      radial, factor, polar, None, inner[nodes])
        if np.any(loss != -1):
            raise ValueError("A section intercepted a paraxial test ray")
    values = [_paraxial(group, .25)["cc_mm"] for group in states.reshape(count+1, 5, *pencil.shape)]
    error = sum(values[:-1])-values[-1]
    if abs(error) > 1.e-6:
        raise ValueError("Sum of regional derivatives failed to recover the full-column derivative")
    return dict(field_sha256=plan["field_sha256"], bounds_mm=(z[cuts]*1.e3).tolist(),
                partial_cc_mm=values[:-1], full_cc_mm=values[-1], closure_error_mm=error)


def measure(cache, *, objective=False, coil=False):
    profile = load_profile(default_fem_profile())
    root = bundled_root() / "docs/nanoprobe/data"
    names = ("flux", "objective") if objective else ("cc", "flux")
    if coil:
        old, new = [load_profile(root / f"large_angle_coil/{key}.json") for key in ("reference", "proposal")]
    else:
        old, new = [load_profile(root / f"large_angle_{key}/proposal.json") for key in names]
    if old["field_sha256"] != new["cc_correction"]["baseline_field_sha256"]:
        raise ValueError("Current-preserving comparison needs its parent plan")
    count, seed = (524288, 98731) if objective else (262144, 69847)
    if coil:
        count, seed = 1048576, 302781
    mesh, _, rays, _ = incident(profile, cache, count, seed, old["c1_diameter_um"])
    source = effective_source_mm(rays[0])
    pencil = _pencil(mesh["z"][0]-.001*source)
    result = dict(schema="cc-axial-partials-v1", effective_object_mm=source,
                  scope="Partial energy derivatives in the complete magnetic field. "
                        "The field at a given z can include several windings.")
    for label, plan in (("before", old), ("after", new)):
        result[label] = _measure(profile, mesh, plan, pencil, rays[0])
        print(label, result[label], flush=True)
    return result


def plot(record, path):
    """Show operating contributions and small signed changes on separate scales."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, cool, warm, light = "#152e46", "#007d80", "#904c65", "#d8e5ea"
    a, b = [record[key] for key in ("before", "after")]
    bounds = a["bounds_mm"]
    new = np.array(b["partial_cc_mm"])
    changes = (new-a["partial_cc_mm"])*1000.
    total = b["full_cc_mm"]
    fig = plt.figure(figsize=(11.4, 5.5), facecolor="#fcfdff")
    fig.text(.045, .892, "Large Angle   /   Where the chromatic response changes",
             fontsize=19, weight="bold", color=ink)
    fig.text(.046, .810, f"New Cc   {total:.5f} mm       ·       Net change   "
             f"{changes.sum():+.2f} µm       ·       All lens fields active at every step",
             fontsize=11.5, color=ink)
    left = fig.add_axes([.207, .157, .333, .554])
    right = fig.add_axes([.648, .157, .302, .554])
    for ax in (left, right):
        ax.set(ylim=(len(new)-.5, -.5), facecolor="#fcfdff")
        ax.spines[:].set_visible(False)
        ax.tick_params(axis="both", colors=ink, length=0, labelsize=10)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=light, lw=.8)
    y = np.arange(len(new))
    labels = [f"{lo:g} – {hi:g}" for lo, hi in zip(bounds, bounds[1:])]
    left.set(yticks=y, yticklabels=labels, xlim=(0., 2.28), xticks=[0., .5, 1., 1.5, 2.])
    if new.max() < .65:
        left.set(xlim=(0., .85), xticks=[0., .2, .4, .6, .8])
    left.tick_params(axis="y", pad=16)
    left.barh(y, new, color=ink, height=.42)
    left.set_title("New partial Cc (mm)", loc="left", fontsize=11, color=ink, weight="bold", pad=12)
    wide = np.max(np.abs(changes)) > 8.
    if wide:
        extent = np.max(np.abs(changes))
        right.set(yticks=[], xlim=(min(changes.min(), 0.)-.36*extent,
                                    max(changes.max(), 0.)+.36*extent))
        right.locator_params(axis="x", nbins=5)
    else:
        right.set(yticks=[], xlim=(-10.9, 11.4), xticks=[-10, -5, 0, 5, 10])
    right.set_title("Change from previous fit (µm)", loc="left", color=ink, fontsize=11, weight="bold", pad=12)
    right.axvline(0., color=ink, lw=.8)
    colors = [warm if x > 0 else cool for x in changes]
    right.barh(y, changes, color=colors, height=.42)
    for i, (value, change) in enumerate(zip(new, changes)):
        left.text(value+.04, i, f"{value:.4f}", ha="left", va="center", fontsize=10, color=ink)
        right.text(change+np.sign(change)*(.025*extent if wide else .35), i, f"{change:+.2f}",
                   ha="left" if change >= 0. else "right", va="center", color=colors[i],
                   fontsize=10, weight="bold")
    fig.text(.045, .733, "Axial interval (mm)", color=ink, weight="bold", fontsize=11)
    fig.text(.045, .043, "Each interval varies the energy term locally. Its effect on focus includes "
             "transport through all downstream fields.", color=ink, fontsize=10)
    fig.savefig(path, dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path, required=True)
    parser.add_argument("--plot", type=Path, help="Optional new PNG path")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--objective", action="store_true", help="Compare the objective design with its baseline")
    mode.add_argument("--coil", action="store_true", help="Compare the P2 objective and matched boundary target")
    args = parser.parse_args()
    if args.output.exists() or (args.plot and args.plot.exists()):
        parser.error("Use a new report file")
    limit_worker()
    record = measure(args.gun_cache, objective=args.objective, coil=args.coil)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(record, stream, indent=2, allow_nan=False)
        stream.write("\n")
    if args.plot:
        plot(record, args.plot)


if __name__ == "__main__":
    main()
