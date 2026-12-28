"""Inspect signed objective fields and the numerical vacuum boundary target.

Compare two verified illumination plans on their common column grid. The
third field holds every new winding current fixed with the added boundary
term switched off. This isolates the field change, without any refocusing.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

from temsim.fem import objective_field as gap
from temsim.fem.illumination import compose_field
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.fem.window_study import WindowStudy


def _axis(z, field, specimen):
    """Report the incident half-height crossing of the dominant signed peak."""
    fit = CubicSpline(z, field, extrapolate=False)
    stationary = fit.derivative().roots(extrapolate=False)
    candidates = np.r_[z[0], stationary[np.isfinite(stationary)], z[-1]]
    peak_z = float(candidates[np.argmax(abs(fit(candidates)))])
    peak = float(fit(peak_z))
    surface = float(fit(specimen))

    def incoming(plane, value):
        nodes = fit.solve(.5*value, extrapolate=False)
        left = nodes[nodes < plane]
        if not left.size or not np.isfinite(value) or value == 0.:
            raise ValueError("No incoming half-height crossing on the sampled objective interval")
        return float(left.max())

    crossing = incoming(peak_z, peak)
    return dict(specimen_T=surface, peak_T=peak, peak_z_mm=peak_z,
                peak_at_endpoint=bool(peak_z in (z[0], z[-1])),
                half_peak_incoming_z_mm=crossing, peak_to_half_peak_mm=peak_z-crossing,
                specimen_to_half_peak_mm=specimen-crossing,
                specimen_to_half_specimen_mm=specimen-incoming(specimen, surface))


def _extrema(z, values):
    lo, hi = int(np.argmin(values)), int(np.argmax(values))
    return dict(min_T=float(values[lo]), min_z_mm=float(z[lo]),
                max_T=float(values[hi]), max_z_mm=float(z[hi]))


def _summary(z, r, bz, specimen, first, current, digest):
    face = gap.CENTER_MM-gap.HALF_GAP_MM
    inside = (z >= face-1.e-9) & (z <= gap.CENTER_MM+gap.HALF_GAP_MM+1.e-9)
    # Opposition to the simultaneous axis value excludes a change of sign
    # shared by the whole cross-section near the upstream hard-edge cutoff.
    section = bz[inside]
    opposite = (section*section[:, :1]) < 0.
    wall = z[inside][opposite[:, -1]]
    earlier = z < first-1.e-9
    return dict(field_sha256=digest, series_objective_A=current,
                axis=_axis(z, bz[:, 0], specimen),
                sampled_axis_before_window=_extrema(z[earlier], bz[earlier, 0]),
                sampled_gap_wall=_extrema(z[inside], section[:, -1]),
                gap_wall_opposite_axis_z_mm=wall.tolist(),
                first_opposite_radius_mm=float(r[np.any(opposite, axis=0)].min()) if opposite.any() else None)


def _convergence(weights):
    """Check truncation of the added harmonic solution before table interpolation."""
    wall_z = gap.CENTER_MM+np.linspace(-gap.HALF_GAP_MM, gap.HALF_GAP_MM, 1081)
    target = gap.boundary(wall_z, weights)
    z = np.linspace(gap.START_MM, gap.CENTER_MM+gap.HALF_GAP_MM, 695)
    r = np.linspace(0., .2, 5)
    result = dict(wall_T=_extrema(wall_z, target),
                  analytic_wall_integral_T_mm=float(gap.WIDTH_MM*sum(weights)),
                  quadrature_wall_integral_T_mm=float(trapezoid(target, wall_z)),
                  wall_step_mm=float(wall_z[1]-wall_z[0]),
                  probe_z_range_mm=[float(z[0]), float(z[-1])],
                  probe_z_samples=len(z), probe_radii_mm=r.tolist(),
                  scope="The continuous target integrates to zero over the gap. The truncated series "
                        "integrates to zero over its period and leaks slightly outside the gap. "
                        "The comparisons cover the harmonic addition before table interpolation.")
    for key, modes, period in (("original", gap.MODES, gap.PERIOD_MM),
                               ("double_modes", 2*gap.MODES, gap.PERIOD_MM),
                               ("double_period", 2*gap.MODES, 2*gap.PERIOD_MM)):
        br, bz = gap.continuation(z, r, weights, modes=modes, period=period)
        wall = gap.continuation(wall_z, [gap.WALL_MM], weights, modes=modes, period=period)[1][:, 0]
        row = dict(modes=modes, period_mm=period,
                   gap_wall_integral_T_mm=float(trapezoid(wall, wall_z)),
                   max_gap_wall_error_T=float(np.max(abs(wall-target))))
        if key == "original":
            ref_r, ref_z = br, bz
        else:
            row.update(max_change_br_T=float(np.max(abs(br-ref_r))),
                       max_change_bz_T=float(np.max(abs(bz-ref_z))))
        result[key] = row
    return result


def measure(profile, before, after):
    if ("objective_field" in before or "objective_field" not in after
            or after["cc_correction"]["baseline_field_sha256"] != before["field_sha256"]
            or any(plan["mode"] != "nano_probe_large_angle" or plan["geometry"] != "installed"
                   or plan["round_only"] or plan["split"] is not None for plan in (before, after))
            or any(before[k] != after[k] for k in ("c1_diameter_um", "foil_diameter_um"))
            or any(before["lenses_A"][k] != after["lenses_A"][k] for k in ("C1", "C2"))):
        raise ValueError("Require the parent and selected objective plans with unchanged condensers")
    base = load_bore_table(profile, "column")
    study = WindowStudy(profile, base)
    control = compose_field(study, after["current_A"])
    first = next(row["window_from_tip_mm"][0] for key, row in study.windows.items()
                 if key.startswith("objective_lens/"))
    weights = after["objective_field"]["wall_delta_T"]
    section, delta = gap.polar_delta(base, weights)
    z = base["z_m"][section]*1000.
    r = base["radii_m"]*1000.
    specimen = profile["specimen_upper_surface_z_mm"]
    report = dict(schema="objective-field-profile-v1", specimen_z_mm=specimen,
                  sampled_z_range_mm=[float(z[0]), float(z[-1])],
                  winding_window_start_mm=first, objective_field=after["objective_field"],
                  scope="Signed azimuthal means from the linear FEM column. The target adds a "
                        "vacuum boundary solution. Physical realization needs its own design and solve.",
                  convention="On-axis peaks and half-height points use the column cubic spline. "
                             "Distances run upstream from the stated reference. The downstream table "
                             "ends inside the gap. Wall and reversal statistics use native grid nodes.",
                  convergence=_convergence(weights))
    # The small Fourier truncation error near the axis excludes the coarser
    # axial grid used by the actual column. Check that interpolation separately.
    inner = r <= .2
    probe = np.linspace(z[0], specimen, 10*(len(z)-1)+1)
    direct = gap.continuation(probe, r[inner], weights)[1]
    interp = CubicSpline(z, delta[:, inner, 0, 2])(probe)
    report["addition_axial_interpolation"] = dict(
        scope="Cubic interpolation of the sampled addition compared with direct harmonic evaluation.",
        probe_z_range_mm=[float(probe[0]), float(probe[-1])], probe_z_samples=len(probe),
        radii_mm=r[inner].tolist(), max_error_bz_T=float(np.max(abs(interp-direct))),
        max_specimen_error_bz_T=float(np.max(abs(interp[-1]-direct[-1]))))
    columns = dict(z_mm=z, offset_from_specimen_mm=z-specimen)
    for name, plan in (("without_target", after), ("before", before), ("after", after)):
        table = control if name == "without_target" else trial_fields(profile, plan)[0]
        if name == "after" and not np.array_equal(table["polar_field_T"][section],
                                                  control["polar_field_T"][section]+delta):
            raise ValueError("Target increment differs from the verified field")
        bz = table["polar_field_T"][section, :, :, 2].mean(axis=2)
        report[name] = _summary(z, r, bz, specimen, first, plan["lenses_A"]["OL"], str(table["field_sha"]))
        columns[name+"_axis_T"] = bz[:, 0]
        columns[name+"_wall_T"] = bz[:, -1]
    columns["added_axis_T"] = delta[:, 0, 0, 2]
    columns["added_wall_T"] = delta[:, -1, 0, 2]
    columns["target_wall_T"] = gap.boundary(z, weights)
    columns.update({f"after_r_{rad:.3f}_mm_T": line for rad, line in zip(r, bz.T, strict=True)})
    return report, columns, r, bz


def draw(report, columns, r, bz, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import AsinhNorm

    ink, teal, plum, amber, line = "#152e46", "#007d80", "#904c65", "#9d6510", "#d8e5ea"
    fig = plt.figure(figsize=(12.8, 8.65), facecolor="#fcfdff")
    fig.text(.055, .93, "Large Angle    /    Magnetic field in the objective bore",
             fontsize=21, weight="bold", color=ink)
    fig.text(.056, .884, "Linear FEM winding fields   +   axisymmetric vacuum solution"
             "       ·       Axial distances measured from the specimen, positive downstream",
             fontsize=11.5, color=ink)
    axis = fig.add_axes([.082, .540, .39, .255])
    wall = fig.add_axes([.579, .540, .39, .255])
    image = fig.add_axes([.082, .138, .39, .202])
    specimen = report["specimen_z_mm"]
    x = columns["z_mm"]-specimen
    for ax in (axis, wall, image):
        ax.tick_params(colors=ink, labelsize=10, length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Axial offset (mm)", color=ink, fontsize=10.5)
        ax.set_axisbelow(True)
        ax.grid(color=line, lw=.7)
        ax.axvline(0., color=ink, lw=1., ls=":", zorder=3)
    for ax in (axis, wall):
        ax.axhline(0., color=ink, lw=.7, alpha=.7)
        ax.set_ylabel("Signed Bz (T)", color=ink, fontsize=11)
        ax.axvspan(-gap.HALF_GAP_MM, gap.HALF_GAP_MM, color="#edf4f5", zorder=-1)
    axis.set_title("On axis     /     Incoming half-height marked", loc="left",
                   fontsize=12.5, color=ink, weight="bold", pad=13)
    axis.set_xlim(-8, x[-1])
    dense = np.linspace(-8, x[-1], 500)
    for key, label, color, style in (("before", "Previous", plum, "--"),
                                     ("without_target", "New currents only", amber, "-."),
                                     ("after", "Selected", teal, "-")):
        values = report[key]["axis"]
        axis.plot(dense, CubicSpline(x, columns[key+"_axis_T"])(dense),
                  ls=style, color=color, lw=2.2, label=label)
        axis.plot(values["half_peak_incoming_z_mm"]-specimen, .5*values["peak_T"],
                  marker="o", color=color, ms=7, mec="white", mew=1.2)
    axis.legend(loc="lower left", frameon=False, fontsize=10, labelcolor=ink, handlelength=3)
    wall.set_title(f"At the bore wall     /     Radius {gap.WALL_MM:.2f} mm",
                   loc="left", fontsize=12.5, color=ink, weight="bold", pad=13)
    wall.set_xlim(-3.3, 3.)
    gap_z = gap.CENTER_MM+np.linspace(-gap.HALF_GAP_MM, gap.HALF_GAP_MM, 500)
    target = gap.boundary(gap_z, report["objective_field"]["wall_delta_T"])
    wall.plot(gap_z-specimen, target, color=plum, lw=2., ls="--", label="Boundary change")
    wall.plot(x, columns["after_wall_T"], color=teal, marker="o", ms=4.4, mec="white", mew=.5,
              lw=1.75, label="Selected total")
    wall.legend(loc="lower right", frameon=False, fontsize=9.7, labelcolor=ink, handlelength=2.2)
    image.set_title("Selected Bz (T)     /     Half-section in the bore", loc="left",
                    fontsize=12.5, color=ink, weight="bold", pad=13)
    image.grid(False)
    image.set(xlim=(-4., x[-1]), ylim=(0., r[-1]))
    image.set_ylabel("Radius (mm)", fontsize=11, color=ink)
    part = x >= -4.5
    bound = np.max(abs(bz[part]))
    norm = AsinhNorm(linear_width=.6, vmin=-bound, vmax=bound)
    mesh = image.pcolormesh(x[part], r, bz[part].T, norm=norm, cmap="RdBu_r", shading="nearest")
    image.contour(x[part], r, bz[part].T, [0.], colors=ink, linewidths=.95)
    cb = fig.colorbar(mesh, cax=fig.add_axes([.083, .059, .388, .012]), orientation="horizontal",
                      ticks=[n for n in (-30, -10, -3, -1, 0, 1, 3, 10, 30) if abs(n) < bound], format="%g")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=ink, labelsize=9.5, length=0, pad=4)
    left = .564
    fig.text(left, .355, "Field at the specimen and incoming width", fontsize=12.5, color=ink, weight="bold")
    for col, key, label, color in ((.830, "before", "Previous", plum), (.956, "after", "Selected", teal)):
        fig.text(col, .313, label, ha="right", fontsize=10.7, weight="bold", color=color)
        for i, metric in enumerate(("specimen_T", "peak_T", "peak_to_half_peak_mm")):
            value = report[key]["axis"][metric]
            fig.text(col, .276-.034*i, f"{value:.3f}", ha="right", fontsize=10.7, color=ink)
    for i, label in enumerate(("On-axis Bz (T)", "On-axis peak (T)", "Peak to half-peak (mm)")):
        fig.text(left, .276-.034*i, label, fontsize=10.5, color=ink)
    pos = report["after"]["sampled_gap_wall"]
    sense = "Wall polarity reversal" if report["after"]["gap_wall_opposite_axis_z_mm"] else "Gap wall"
    fig.text(left, .156, f"{sense}    /    {pos['min_T']:+.2f} to {pos['max_T']:+.2f} T sampled",
             fontsize=11, color=plum, weight="bold")
    fig.text(left, .117, f"The FEM table ends {x[-1]:.1f} mm downstream of the specimen.\n"
             "The wall target extends to the far pole. Its physical realization\n"
             "requires a separate magnetic circuit design and field solve.",
             fontsize=10.2, color=ink, va="top", linespacing=1.4)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Previous illumination proposal JSON")
    parser.add_argument("after", type=Path, help="Selected illumination proposal JSON with the objective target")
    parser.add_argument("output", type=Path, help="New output directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    limit_worker()
    result = measure(*map(load_profile, (default_fem_profile(), args.before, args.after)))
    report, columns = result[:2]
    args.output.mkdir(parents=True)
    with (args.output/"profile.json").open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    np.savetxt(args.output/"profile.csv", np.column_stack(tuple(columns.values())),
               header=",".join(columns), delimiter=",", comments="", fmt="%.15g")
    draw(*result, args.output/"profile.png")
    print("Selected axis", report["after"]["axis"])
    print("Sampled gap wall", report["after"]["sampled_gap_wall"])


if __name__ == "__main__":
    main()
