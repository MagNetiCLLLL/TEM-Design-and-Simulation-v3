"""Compare the earlier prescribed wall field with a solved P2 objective insert.

The beam enters from negative z. Distances are measured from the centre
of the objective gap. The small upper-surface offset is retained for
specimen measurements. Fields beyond the surface are only for inspection.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem import objective_coil as coil, objective_field as wall
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields
from temsim.module_manifest import read_document


def _previous(profile, before, x):
    """Continue only the symmetric winding outside its sampled support."""
    table = trial_fields(profile, before)[0]
    grid = table["z_m"]*1000.-coil.CENTER_MM
    winding = CubicSpline(grid, table["winding_only_T"][:, 0, :, 2].mean(axis=1),
                          extrapolate=False)
    end = round(float(grid[-1]), 9)
    overlap = np.linspace(0., grid[-1], 201)
    mismatch = np.max(abs(winding(overlap)-winding(-overlap)))
    reflected = x > end+1.e-9
    if not 0. < end < wall.HALF_GAP_MM or mismatch > .001:
        raise ValueError("Check the overlapping winding field before reflecting it")
    background = winding(np.minimum(np.where(reflected, -x, x), grid[-1]))
    addition = wall.continuation(coil.CENTER_MM+x, [0.], before["objective_field"]["wall_delta_T"])[1]
    return background, addition[:, 0], reflected, dict(
        field_sha256=before["field_sha256"], series_A=before["lenses_A"]["OL"],
        table_end_mm=end, max_winding_reflection_mismatch_T=mismatch,
        downstream="Beyond the table, reflect only the winding Bz. Evaluate the asymmetric "
                   "wall correction directly at every z. The extension is for display only.")


def _axis(x, field, specimen):
    """Widths referenced to the specimen and to the signed extremum."""
    fit = CubicSpline(x, field, extrapolate=False)
    points = np.r_[x[0], fit.derivative().roots(extrapolate=False), x[-1]]
    points = points[np.isfinite(points)]
    peak = float(points[np.argmax(abs(fit(points)))])

    def half(position):
        roots = fit.solve(.5*fit(position), extrapolate=False)
        earlier = roots[roots < position]
        if not earlier.size:
            raise ValueError("No incident half-height crossing on the plotted interval")
        return float(earlier.max())

    incoming = fit(np.r_[points[points < specimen], specimen])
    return dict(specimen_T=float(fit(specimen)), specimen_to_half_specimen_mm=specimen-half(specimen),
                peak_T=float(fit(peak)), peak_z_mm=peak, peak_to_half_peak_mm=peak-half(peak),
                incoming_min_T=float(incoming.min()), incoming_max_T=float(incoming.max()))


def _geometry(profile, meta, spec):
    parts = {p["key"]: p for p in read_document(input_file(profile, "column_manifest"))["parts"]}
    holder = parts["sample_holder"]
    center = holder["local_center_z_mm"]+profile["gun_exit_z_mm"]-coil.CENTER_MM
    extent = (center+np.array([-1., 1.])*holder["holder_tip_thickness_mm"]/2).tolist()
    rings = np.asarray(meta["rings_mm"])
    if max(rings[:, 3]) > holder["holder_tip_end_x_mm"]:
        raise ValueError("Check the holder shaft clearance")
    axial = np.maximum(extent[0]-rings[:, 1], rings[:, 0]-extent[1])
    bore = parts["objective_upper_pole"]["mechanical_bore_diameter_mm"]/2
    if min(axial) <= 0 or min(rings[:, 2]) < bore:
        raise ValueError("Winding intersects the level holder envelope or the clear bore")
    rows = []
    for i, (bounds, amp_turns) in enumerate(zip(meta["rings_mm"], spec["coil_at"], strict=True)):
        a, b, ri, ro = bounds
        rows.append(dict(ring=i+1, zr_bounds_mm=bounds, ampere_turns=amp_turns,
                         mean_J_A_mm2=amp_turns/((b-a)*(ro-ri)), holder_clearance_mm=axial[i]))
    return dict(series_A=spec["main_A"], series=meta["series"], rings=rows,
                bore_radius_mm=bore, holder_z_mm=extent, nearest_holder_clearance_mm=min(axial),
                radial_clearance_to_bore_mm=min(rings[:, 2])-bore,
                scope="Bare winding sections and the nominal holder arm at zero tilt. "
                      "Supports, leads, insulation, stage travel, tilt and detector access require separate checks.")


def measure(profile, before, after, path):
    spec = after["objective_field"]
    expected = coil.specification(spec["main_A"], spec["coil_at"], substeps=spec.get("rk_substeps", 4),
                                  path=path)
    if spec != expected or before["objective_field"]["schema"] != wall.SCHEMA:
        raise ValueError("Check the previous wall proposal and the selected coil basis")
    if after.get("lenses_A", {}).get("OL", expected["main_A"]) != expected["main_A"]:
        raise ValueError("Inconsistent main series current")
    basis = coil.read_basis(path)
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["metadata"]))
        radius = float(data["radius_mm"])
    specimen = profile["specimen_upper_surface_z_mm"]-coil.CENTER_MM
    x = np.linspace(-10.9, 8., 1891)
    r = np.linspace(0., radius, 142)
    background, addition, extrap, info = _previous(profile, before, x)
    previous = background+addition
    spectrum = basis @ np.r_[spec["main_A"], spec["coil_at"]]
    nodes = (x+coil.CENTER_MM)*.001
    # Include the same vector-potential taper as the electron integrator.
    full = coil.component(nodes, r*.001, 1, spectrum)
    br, bz = full[:, :, 0, 0], full[:, :, 0, 2]
    main = coil.component(nodes, r[:1]*.001, 1, basis[:, 0]*spec["main_A"])[:, 0, 0, 2]
    selected = bz[:, 0]
    info["axis"] = _axis(x, previous, specimen)
    if info["axis"]["peak_z_mm"] >= info["table_end_mm"]:
        raise ValueError("Previous peak depends on the reflected winding extension")
    incident = x <= specimen
    report = dict(
        schema="objective-coil-profile-v1", center_from_tip_mm=coil.CENTER_MM,
        specimen_offset_mm=specimen, previous=info, main_only=_axis(x, main, specimen),
        selected=_axis(x, selected, specimen), objective_field=spec,
        geometry=_geometry(profile, meta, spec),
        mesh={k: meta[k] for k in ("model", "pitch_mm", "padding_mm", "nodes", "elements",
                                   "relative_residuals", "integrated_turns")},
        sampled_bore=dict(z_mm=[x[0], x[-1]], z_pitch_mm=.01,
                          radius_mm=radius, r_pitch_mm=r[1],
                          Bz_range_T=[bz.min(), bz.max()], Br_range_T=[br.min(), br.max()],
                          peak_magnitude_T=np.hypot(br, bz).max()),
        incident_axis_delta_T=dict(rms=np.sqrt(np.mean((selected[incident]-previous[incident])**2)),
                                   max_abs=np.max(abs(selected[incident]-previous[incident]))),
        convention="All z except center_from_tip_mm are relative to gap center with +z downstream. "
                   "Half heights use the last crossing before the reference plane. The peak is the "
                   "signed value at maximum absolute Bz. The map stops at the P2 extraction radius.")
    columns = dict(z_mm=x, z_from_tip_mm=x+coil.CENTER_MM, previous_winding_reflected=extrap.astype(int),
                   previous_winding_Bz_T=background, previous_wall_addition_Bz_T=addition,
                   previous_axis_Bz_T=previous, main_only_axis_Bz_T=main, rings_axis_Bz_T=selected-main,
                   selected_axis_Bz_T=selected, selected_outer_Bz_T=bz[:, -1], selected_outer_Br_T=br[:, -1])
    return report, columns, meta, r, bz


def draw(report, columns, meta, r, bz, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import AsinhNorm
    from matplotlib.patches import Rectangle

    ink, teal, plum, amber = "#152e46", "#007d80", "#904c65", "#a05b06"
    line, paper = "#d8e5ea", "#fcfdff"
    fig = plt.figure(figsize=(15, 10.5), facecolor=paper)
    fig.text(.052, .937, "Large Angle    /    Objective poles and auxiliary windings",
             fontsize=22, color=ink, weight="bold")
    fig.text(.053, .897, "Linear axisymmetric FEM    ·    Quadratic triangles    ·    "
             "The beam travels left to right. The gap center is at 0 mm.", fontsize=12, color=ink)
    geo = report["geometry"]
    x = columns["z_mm"]
    section = fig.add_axes([.065, .462, .556, .382])
    axis = fig.add_axes([.065, .106, .556, .228])
    for ax in (section, axis):
        ax.set_xlim(x[0], x[-1])
        ax.tick_params(colors=ink, labelsize=10, length=0, pad=5)
        ax.spines[:].set_visible(False)
        ax.set_xlabel("Axial offset (mm)", color=ink, fontsize=10.5)
        ax.set_axisbelow(True)
        ax.grid(color=line, lw=.7)
        ax.axvline(0., color=ink, lw=1., ls=":", zorder=3)
    section.set_ylim(0., 10.)
    section.set_ylabel("Radius (mm)", color=ink, fontsize=11)
    section.set_title("Pole section    /    Signed axial field in the bore", loc="left",
                      fontsize=13, weight="bold", color=ink, pad=11)
    bound = float(np.max(abs(bz)))
    norm = AsinhNorm(linear_width=1., vmin=-bound, vmax=bound)
    mesh = section.pcolormesh(x, r, bz.T, norm=norm, cmap="RdBu_r", shading="nearest")
    cb = fig.colorbar(mesh, cax=fig.add_axes([.632, .462, .012, .382]),
                      ticks=[t for t in (-200, -100, -50, -20, -10, -3, -1, 0, 1, 3, 10, 20, 50, 100, 200)
                             if abs(t) < bound], format="%g")
    cb.outline.set_visible(False)
    cb.ax.tick_params(colors=ink, labelsize=9.5, length=0, pad=4)
    cb.ax.set_title("Bz (T)", color=ink, fontsize=10, pad=9)
    for key in ("objective_upper_pole/body", "objective_lower_pole/body"):
        zr = np.asarray(meta["iron"][key]["zr_mm"])
        section.fill(*zr.T, facecolor="#cedbe4", edgecolor="#496981", lw=1.3)
    for z, name in [(-7.9, "Upper pole"), (6., "Lower pole")]:
        section.text(z, 4.02, name, ha="center", color=ink, fontsize=10.5, weight="bold")
    a, b = geo["holder_z_mm"]
    section.axvspan(a, b, ymin=geo["bore_radius_mm"]/10., color="#e3e8ec")
    section.text(0., 7.5, "Holder arm", va="center", ha="center", rotation=90,
                 color=ink, fontsize=10, bbox=dict(facecolor="#e3e8ec", edgecolor="none", pad=1))
    for row in geo["rings"]:
        a, b, low, high = row["zr_bounds_mm"]
        tint = teal if row["ampere_turns"] >= 0 else plum
        section.add_patch(Rectangle((a, low), b-a, high-low, facecolor=tint, edgecolor="none"))
        section.text((a+b)/2, (low+high)/2, str(row["ring"]), color="white", ha="center",
                     va="center", weight="bold", fontsize=10.5)
    section.text(-10.35, 9.14, "Incident side", color=ink, weight="bold", fontsize=10.5)
    section.annotate("", xy=(-6.5, 8.72), xytext=(-10.35, 8.72),
                     arrowprops=dict(arrowstyle="->", color=ink, lw=1.4))
    nearest = min(geo["rings"], key=lambda row: row["holder_clearance_mm"])
    z1, z2, _, ro = nearest["zr_bounds_mm"]
    edge = z2 if z2 < 0 else z1
    offset = (edge+geo["holder_z_mm"][int(edge > 0)])/2.
    section.annotate(f'{geo["nearest_holder_clearance_mm"]:.2f} mm',
                     xy=(offset, ro-.1), xytext=(-1.7, 5.55), color=ink, ha="center", fontsize=10,
                     arrowprops=dict(arrowstyle="-", color=ink, lw=.9))
    end = report["previous"]["table_end_mm"]
    axis.axvspan(0., x[-1], color="#edf3f7", zorder=-2)
    axis.axhline(0., color=ink, lw=.8)
    axis.set_title("On-axis field    /    Shading marks the downstream side", loc="left",
                   color=ink, weight="bold", fontsize=13, pad=13)
    axis.set_ylabel("Signed Bz (T)", color=ink, fontsize=11)
    axis.plot(x, columns["main_only_axis_Bz_T"], color=amber, lw=2., ls="-.", label="Main only")
    prev = columns["previous_axis_Bz_T"]
    axis.plot(x[x <= end+1.e-9], prev[x <= end+1.e-9], color=plum, lw=2.2, ls="--", label="Wall target")
    axis.plot(x[x >= end-1.e-9], prev[x >= end-1.e-9], color=plum, lw=2.1, ls=":", label="Extended target")
    axis.plot(x, columns["selected_axis_Bz_T"], color=teal, lw=2.6, label="Main + rings")
    axis.legend(loc="lower left", frameon=False, fontsize=10, labelcolor=ink, handlelength=3.)
    fig.text(.065, .028, f"Beyond +{end:.1f} mm the dotted curve reflects only the previous "
             "winding field. The wall correction stays asymmetric.", color=ink, fontsize=10)
    left, right = .697, .963

    def text(x, y, value, color=ink, size=10.7, bold=False, right=False):
        fig.text(x, y, value, ha="right" if right else "left", fontsize=size,
                 weight="bold" if bold else "normal", color=color)

    text(left, .861, "Auxiliary winding sections", size=13, bold=True)
    for x0, label in zip((left+.028, .817, .905, right), ("Ring", "z (mm)", "r (mm)", "kA·turn")):
        text(x0, .820, label, size=10, bold=True, right=True)
    for i, row in enumerate(geo["rings"]):
        y = .786-.030*i
        a, b, lo, hi = row["zr_bounds_mm"]
        tint = teal if row["ampere_turns"] >= 0 else plum
        text(left+.02, y, str(i+1), tint, bold=True, right=True)
        text(.817, y, f"{a:.2f} … {b:.2f}", size=10., right=True)
        text(.905, y, f"{lo:.2f} … {hi:.2f}", size=10., right=True)
        text(right, y, f'{row["ampere_turns"]/1000:+.2f}', tint, size=10., bold=True, right=True)
    turns = " + ".join(str(source["turns"]) for source in geo["series"])
    text(left, .565, f'Main winding    {geo["series_A"]:+.4f} A    /    {turns} turns', bold=True)
    text(left, .529, f'Clear bore radius    {geo["bore_radius_mm"]:.2f} mm')
    text(left, .500, f'Field map radius    {r[-1]:.2f} mm')
    text(left, .447, 'At zero tilt, the nearest ring clears the holder\n'
         f'by {geo["nearest_holder_clearance_mm"]:.2f} mm. This excludes insulation and leads.',
         size=10.3)
    text(left, .351, "Axial field comparison", size=13, bold=True)
    for key, heading, pos, color in (("previous", "Target", .854, plum),
                                    ("main_only", "Main", .909, amber), ("selected", "All", right, teal)):
        text(pos, .308, heading, color, bold=True, right=True)
        values = report[key]["axis"] if key == "previous" else report[key]
        for i, metric in enumerate(("specimen_T", "peak_T", "peak_z_mm", "specimen_to_half_specimen_mm")):
            text(pos, .272-.036*i, f"{values[metric]:.3f}", size=10.4, right=True)
    for i, label in enumerate(("At specimen (T)", "Peak field (T)", "Peak z (mm)", "Incoming span (mm)")):
        text(left, .272-.036*i, label, size=10.4)
    text(left, .094, "Incoming span measures the distance from the\nspecimen to half its field on the incident side.",
         size=10.2)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def export(output, result):
    report, columns = result[:2]
    output.mkdir(parents=True)
    (output/"profile.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    np.savetxt(output/"profile.csv", np.column_stack(tuple(columns.values())),
               header=",".join(columns), delimiter=",", comments="", fmt="%.15g")
    draw(*result, output/"profile.png")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Previous wall proposal JSON")
    parser.add_argument("after", type=Path, help="Selected winding proposal JSON")
    parser.add_argument("output", type=Path, help="New directory for the profile and figures")
    parser.add_argument("--basis", type=Path, default=coil.BASIS)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    limit_worker()
    result = measure(load_profile(default_fem_profile()), load_profile(args.before),
                     load_profile(args.after), args.basis)
    export(args.output, result)
    report = result[0]
    print("Selected field", report["selected"])
    print("Bore", report["sampled_bore"])


if __name__ == "__main__":
    main()
