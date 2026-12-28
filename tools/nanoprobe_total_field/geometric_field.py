"""Compare the signed fields of two Large Angle objective winding proposals.

The same solved iron and winding sections are used on both sides of the
specimen. Only the magnetic support window is reflected downstream.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import betainc

from temsim.fem import objective_coil as coil
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.symmetry import trial_fields

if __package__:
    from .objective_coil_plot import _axis, _geometry
else:
    from objective_coil_plot import _axis, _geometry


def _bore(z, r, spectrum):
    """Window A_phi at both ends of the bore and retain its radial edge field."""
    br, bz, potential = coil.response(coil.CENTER_MM+z, r, spectrum)
    # The width of each taper is 1 mm. The sign of dw/dz changes on
    # the downstream side, and the factor 1000 converts /mm to /m.
    t = np.clip(coil.CENTER_MM-coil.START_MM-abs(z), 0., 1.)[:, None]
    window = betainc(6, 6, t)
    derivative = -np.sign(z[:, None])*1000.*2772.*(t*(1.-t))**5
    return window*br-derivative*potential, window*bz


def _profile(profile, plan, meta, z, r, specimen):
    spec = plan.get("objective_field", {})
    if spec.get("schema") != coil.SCHEMA or plan.get("mode") != "nano_probe_large_angle":
        raise ValueError("Both proposals must use the Large Angle objective winding model")
    # Check the complete field identity, including both main pack currents
    # and the precise archived linear FEM response, before using its spectrum.
    spectrum = trial_fields(profile, plan)[0]["coil_spectrum"]
    br, bz = _bore(z, r, spectrum)
    geometry = _geometry(profile, meta, spec)
    series = []
    for pack in geometry["series"]:
        a, b, inner, outer = pack["zr_bounds_mm"]
        ampere_turns = spec["main_A"]*pack["turns"]
        series.append(dict(pack, ampere_turns=ampere_turns,
                           mean_J_A_mm2=ampere_turns/((b-a)*(outer-inner))))
    geometry["series"] = series
    magnitude = np.hypot(br, bz)
    i, j = np.unravel_index(magnitude.argmax(), magnitude.shape)
    sampled = dict(radius_mm=r[-1], r_pitch_mm=r[1], z_mm=[z[0], z[-1]], z_pitch_mm=z[1]-z[0],
                   peak_magnitude_T=magnitude[i, j], peak_z_mm=z[i], peak_r_mm=r[j],
                   Bz_range_T=[bz.min(), bz.max()], Br_range_T=[br.min(), br.max()])
    metrics = _axis(z, bz[:, 0], specimen)
    return dict(field_sha256=plan["field_sha256"], objective_field=spec, geometry=geometry,
                axis=metrics, sampled_bore=sampled), bz[:, 0].copy()


def measure(profile, before, after):
    """Use one physical coordinate grid and one extraction radius for both profiles."""
    with np.load(coil.BASIS, allow_pickle=False) as archive:
        meta = json.loads(str(archive["metadata"]))
        radius = float(archive["radius_mm"])
    half = coil.CENTER_MM-coil.START_MM
    if not np.allclose(meta["support_mm"], coil.CENTER_MM+np.array([-half, half]), rtol=0., atol=1.e-8):
        raise ValueError("Expected matching incident and downstream objective windows")
    # Match the earlier 10 µm axial sampling exactly and include both
    # hard-window edges. The field vanishes outside the support.
    n = int(np.ceil(half/.01))
    z = np.arange(-n, n+1)*.01
    r = np.linspace(0., radius, round(radius/.02)+1)
    specimen = profile["specimen_upper_surface_z_mm"]-coil.CENTER_MM
    old, reference = _profile(profile, before, meta, z, r, specimen)
    new, selected = _profile(profile, after, meta, z, r, specimen)
    difference = selected-reference
    incoming = np.r_[difference[z < specimen], new["axis"]["specimen_T"]-old["axis"]["specimen_T"]]
    changes = [b-a for a, b in zip(old["objective_field"]["coil_at"],
                                   new["objective_field"]["coil_at"], strict=True)]
    report = dict(schema="geometric-objective-field-v1", center_from_tip_mm=coil.CENTER_MM,
                  specimen_offset_mm=specimen, before=old, after=new, ring_delta_ampere_turns=changes,
                  series_delta_A=new["geometry"]["series_A"]-old["geometry"]["series_A"],
                  incident_axis_delta_T=dict(rms=np.sqrt(np.mean(incoming**2)), max_abs=max(abs(incoming))),
                  basis_geometry=meta,
                  convention="Positive z points downstream. Offsets are from the objective gap center. "
                             "The basis support endpoints are absolute distances from the tip. "
                             "The axial peak is the signed extremum of greatest magnitude. "
                             "Half heights use the closest preceding crossing. Bore maxima are sampled "
                             "through the extraction radius. Current densities use full winding sections. "
                             "This local linear model neglects saturation and heat.")
    columns = dict(z_mm=z, z_from_tip_mm=z+coil.CENTER_MM, before_Bz_T=reference,
                   after_Bz_T=selected, delta_Bz_T=difference)
    return report, columns


def draw(report, columns, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ink, muted, rule, paper = "#152e46", "#486275", "#d8e5ea", "#fbfcfd"
    plum, teal = "#974562", "#007b77"
    fig = plt.figure(figsize=(14, 9), facecolor=paper)

    def text(x, y, value, size=11, color=ink, *, bold=False, right=False):
        fig.text(x, y, value, fontsize=size, color=color, weight="bold" if bold else "normal",
                 ha="right" if right else "left", va="center")

    text(.061, .945, "Large Angle   /   Objective field and winding currents", 21, bold=True)
    text(.062, .898, "Two series windings and seven auxiliary rings on the same linear finite-element mesh. "
         "The beam travels from left to right.", 11.5, muted)
    z = columns["z_mm"]
    pos = report["specimen_offset_mm"]
    field = fig.add_axes([.078, .515, .508, .29])
    delta = fig.add_axes([.078, .162, .508, .214])
    for ax, title, units in ((field, "Axial magnetic field", "On-axis Bz (T)"),
                             (delta, "Field change", "Revised − previous (T)")):
        ax.set_xlim(z[0], z[-1])
        ax.set_title(title, loc="left", fontsize=13, color=ink, weight="bold", pad=12)
        ax.set_ylabel(units, color=ink, fontsize=11)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=10))
        ax.tick_params(colors=ink, length=0, pad=6)
        ax.spines[:].set_visible(False)
        ax.axvspan(pos, z[-1], color="#eaf1f6", zorder=-2)
        ax.axvline(pos, color=muted, lw=1.2, ls=":")
        ax.axhline(0., color=muted, lw=.8)
        ax.set_axisbelow(True)
        ax.grid(color=rule, lw=.7)
        ax.margins(y=.12)
    field.plot(z, columns["after_Bz_T"], color=teal, lw=2.9, label="Revised")
    field.plot(z, columns["before_Bz_T"], color=plum, lw=2.2, ls="--", label="Previous")
    field.legend(frameon=False, loc="lower left", fontsize=10, labelcolor=ink, handlelength=3.)
    delta.plot(z, columns["delta_Bz_T"], color=ink, lw=2.1)
    delta.set_xlabel("Axial offset from gap center (mm)", color=ink, fontsize=11, labelpad=7)

    left, prev, revised, end = .63, .807, .886, .963
    text(left, .833, "Field and excitation", 13, bold=True)
    before, after = report["before"], report["after"]
    labels = ("Series current (A)", "Specimen Bz (T)", "Axial peak Bz (T)", "Peak offset (mm)",
              "Incoming span (mm)", "Bore maximum (T)", "Ring density (kA/mm²)")
    for j, label in enumerate(labels):
        text(left, .749-.041*j, label, 10.5)
    for row, heading, col, color in ((before, "Previous", revised, plum), (after, "Revised", end, teal)):
        axis, geo = row["axis"], row["geometry"]
        values = (geo["series_A"], axis["specimen_T"], axis["peak_T"], axis["peak_z_mm"],
                  axis["specimen_to_half_specimen_mm"], row["sampled_bore"]["peak_magnitude_T"],
                  max(abs(ring["mean_J_A_mm2"]) for ring in geo["rings"])*.001)
        text(col, .789, heading, 10.5, color, bold=True, right=True)
        for j, value in enumerate(values):
            text(col, .749-.041*j, f"{value:.3f}", 10.5, color, right=True)

    text(left, .431, "Auxiliary excitation (kA·turn)", 13, bold=True)
    text(left, .386, "Ring", 10, bold=True)
    for col, title, color in ((prev, "Previous", plum), (revised, "Revised", teal), (end, "Change", ink)):
        text(col, .386, title, 10, color, bold=True, right=True)
    for j, change in enumerate(report["ring_delta_ampere_turns"]):
        height = .348-.032*j
        text(left, height, str(j+1), 10.5)
        for value, col, color in ((before["objective_field"]["coil_at"][j], prev, plum),
                                  (after["objective_field"]["coil_at"][j], revised, teal),
                                  (change, end, ink)):
            text(col, height, f"{value/1000.:+.3f}", 10.5, color, right=True)
    text(.062, .064, "Shading marks the region downstream of the specimen. Incoming span is the upstream "
         "distance to half the specimen field.", 10.5, muted)
    text(.062, .032, f'Bore maximum uses the field magnitude to radius {after["sampled_bore"]["radius_mm"]:.2f} mm. '
         "Ring density is the largest absolute section average. Rings run upstream to downstream.", 10.5, muted)
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path, help="Previous objective winding proposal JSON")
    parser.add_argument("after", type=Path, help="Revised objective winding proposal JSON")
    parser.add_argument("output", type=Path, help="New directory for the comparison")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new output directory")
    limit_worker()
    report, columns = measure(load_profile(default_fem_profile()), load_profile(args.before),
                              load_profile(args.after))
    args.output.mkdir(parents=True)
    (args.output/"profile.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    np.savetxt(args.output/"profile.csv", np.column_stack(tuple(columns.values())), delimiter=",",
               header=",".join(columns), comments="", fmt="%.15g")
    draw(report, columns, args.output/"profile.png")
    for side in ("before", "after"):
        print(side, report[side]["axis"])


if __name__ == "__main__":
    main()
