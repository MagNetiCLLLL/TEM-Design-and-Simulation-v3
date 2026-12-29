"""Read-only Normal B objective section, signed excitations and reverse field."""
from __future__ import annotations

import math

import numpy as np


def check_cartridge(cal, geometry, profile, change):
    """Protect the boundary between the prescribed field and the wound cartridge."""
    stage = cal.get("image_corrector", {})
    enabled = cal.get("physical_objective", False)
    if (enabled is False and "cartridge_A" not in stage
            and profile.get("schema") != "ol-cartridge-v1"):
        return False
    if (enabled is not True or profile.get("schema") != "ol-cartridge-v1"
            or not cal.get("band_optimized") or not stage.get("joint_sha256")
            or cal.get("chromatic_trim") or "post_axis_T" in stage or "axis_coefficients_T" in profile):
        raise ValueError("Inconsistent objective cartridge identity")
    from temsim.fem.image_cartridge import CENTRE, hardware

    installed = hardware()
    currents = stage.get("cartridge_A", {})
    if (profile.get("hardware") != installed
            or profile.get("local_sha256") != stage.get("local_sha256")
            or currents.keys() != installed["packs"].keys()
            or not all(math.isfinite(value) for value in currents.values())
            or profile["main_A"] != cal["currents_a"]["OL"]):
        raise ValueError("The objective cartridge or its excitation changed")
    stops = [s for s in geometry["stops"] if s["key"] == "ol_cartridge"]
    if (len(stops) != 1 or not np.allclose(
            [stops[0]["start_mm"]-CENTRE, stops[0]["end_mm"]-CENTRE, stops[0]["radius_mm"]],
            [installed["start_mm"], installed["stop_mm"], installed["inner_mm"]],
            atol=1.e-7, rtol=0.) or profile["bore_radius_mm"] != installed["inner_mm"]):
        raise ValueError("Transport aperture and cartridge bore differ")
    leak = profile["leakage"]
    z, bz = (np.asarray(leak[k], dtype=float) for k in ("z_mm", "bz_T"))
    sample, peak, rms = (leak[k] for k in ("sample_T", "upstream_peak_T", "upstream_rms_T"))
    # The specimen top surface is 2.5 nm upstream of the centre at z = 0.
    # Validate the hand-off against the interpolated surface field, not the
    # last value of the independent upstream sampling grid.
    if (z.ndim != 1 or bz.shape != z.shape or len(z) < 2 or not np.isfinite([z, bz]).all()
            or not np.all(np.diff(z) > 0.) or abs(z[-1]) > 1.e-7
            or not np.isfinite([sample, peak, rms]).all() or peak < np.max(np.abs(bz))
            or not math.isclose(rms, np.sqrt(np.mean(bz**2)), abs_tol=1.e-13)
            or not math.isclose(change[0], sample, abs_tol=1.e-11)
            or not math.isclose(geometry["sample_z_mm"], CENTRE-.0000025, abs_tol=1.e-7, rel_tol=0.)):
        raise ValueError("Inconsistent upstream field or specimen handoff")
    return True


def _units(values):
    for scale, unit in ((1., "T"), (1.e3, "mT"), (1.e6, "µT"), (1.e9, "nT")):
        if np.max(np.abs(values))*scale >= 1.:
            return scale, unit
    return 1.e12, "pT"


def _short_ampere(value):
    """Bound cell widths for weak bucking currents and high ampere-turns."""
    if 999.5 <= abs(value) < 99999.5:
        return f"{value:+.0f}"
    for digits in (3, 2, 1):
        label = f"{value:+.{digits}g}"
        if len(label) <= 6:
            return label
    return f"{value:+.0e}"


def _current_map(ax, packs, drives, ink, positive, negative):
    """Use one row per winding layer, with signed values at the physical pack indices."""
    from matplotlib.patches import Rectangle

    layers = {}
    for name, pack in packs:
        key = (pack["inner"], pack["outer"], pack["turns"])
        layers.setdefault(key, []).append((name, drives[name]))
    limit = max(abs(v) for v in drives.values()) or 1.
    scale, unit = (1000., "mA") if limit < 2. and any(0. < abs(v) < .01 for v in drives.values()) else (1., "A")
    width = max(map(len, layers.values()))
    ax.set_xlim(0., width)
    ax.set_ylim(len(layers), 0.)
    ax.set_xticks([])
    ax.set_yticks(np.arange(len(layers))+.5, [f"r {r:g}–{R:g} mm\n{n:g} turns" for r, R, n in layers],
                  fontsize=8)
    ax.grid(False)
    ax.set_xlabel(f"Pack ID and signed current ({unit}) in axial order", color=ink)
    for j, layer in enumerate(layers.values()):
        for i, (name, value) in enumerate(layer):
            ax.add_patch(Rectangle((i+.02, j+.02), .96, .96, color=positive if value >= 0 else negative,
                                   lw=0., alpha=.08+.28*abs(value)/limit))
            ax.text(i+.5, j+.5, f"{name}\n{_short_ampere(value*scale)}", color=ink,
                    fontsize=8, ha="center", va="center")


def draw_cartridge(figure, profile, stage, ink, colors):
    """Plot only the hardware and signed field recorded with the current projection."""
    from matplotlib.patches import Rectangle

    steel, copper, fitted, reverse = colors
    housing = profile["hardware"]
    packs = sorted(housing["packs"].items(), key=lambda p: p[1]["start"])
    drives = stage["cartridge_A"]
    leak = profile["leakage"]
    ((section, field), (windings, leakage)) = figure.subplots(2, 2, width_ratios=(1.12, 1.))
    titles = ("Pole pieces and flux return", "Axial field after the specimen",
              "Winding currents", "Reverse field relative to the bare objective")
    for ax, title in zip(figure.axes, titles, strict=True):
        ax.set_facecolor(figure.get_facecolor())
        ax.set_title(title, loc="left", fontsize=11, weight="bold", color=ink, pad=11)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(color=ink, alpha=.12)
        ax.tick_params(colors=ink, labelsize=9, length=0, pad=5)
        if ax is not windings:
            ax.axhline(0., lw=.8, color=ink, alpha=.6)
            ax.set_xlabel("Distance from specimen (mm)", color=ink)
    for block in housing["iron"].values():
        z, r = np.asarray(block["zr_mm"]).T
        for sign in (-1, 1):
            section.fill(z, sign*r, fc=steel, ec=ink, lw=.45, alpha=.9)
    for name, pack in packs:
        start, stop = pack["start"], pack["stop"]
        inner, outer = pack["inner"], pack["outer"]
        for sign in (-1, 1):
            section.add_patch(Rectangle((start, sign*inner), stop-start, sign*(outer-inner),
                                        fc=copper if drives[name] >= 0 else reverse, ec=ink, lw=.5))
        section.text((start+stop)/2, (inner+outer)/2, name, ha="center", va="center",
                     fontsize=7, color=figure.get_facecolor())
    section.set_aspect("equal", adjustable="box")
    section.set_ylabel("Transverse position (mm)", color=ink)
    section.margins(x=.04, y=.06)
    section.text(.5, .5, f"Clear diameter   {2*housing['inner_mm']:g} mm",
                 color=ink, fontsize=9, va="center", ha="center", transform=section.transAxes,
                 bbox=dict(boxstyle="round,pad=.3", ec="none", fc=figure.get_facecolor()))
    _current_map(windings, packs, drives, ink, copper, reverse)
    z = np.asarray(profile["z_mm"])
    old, new = (np.asarray(profile[k]) for k in ("before_t", "after_t"))
    field.set_ylabel("Axial field Bz (T)", color=ink)
    field.plot(z-z[0], old, label="Bare objective", color=steel, ls="--", lw=1.8)
    field.plot(z-z[0], new, label="With cartridge", color=fitted, lw=2.3)
    field.legend(frameon=False, labelcolor=ink, fontsize=9)
    bz = np.asarray(leak["bz_T"])
    scale, unit = _units(bz)
    leakage.set_ylabel(f"Change in Bz ({unit})", color=ink)
    leakage.plot(leak["z_mm"], bz*scale, lw=1.8, color=reverse)
    leakage.plot([-.0000025], [leak["sample_T"]*scale], marker="o", ms=6, color=fitted, label="Specimen")
    leakage.legend(frameon=False, labelcolor=ink, fontsize=9)
    return (f"Blue iron   ·   Orange positive current   ·   Purple negative current"
            f"   ·   z = {housing['start_mm']:g}–{housing['stop_mm']:g} mm"
            f"   ·   Outer radius {housing['outer_mm']:g} mm   ·   OL {profile['main_A']:+.7g} A"
            f"   ·   Peak axial change {profile['peak_axis_trim_T']:.5g} T\n"
            f"Incremental field at specimen {leak['sample_T']:+.5g} T"
            f"   ·   Upstream peak {leak['upstream_peak_T']:.5g} T"
            f"   ·   Last {-leak['z_mm'][0]:g} mm RMS {leak['upstream_rms_T']:.5g} T"
            "   ·   Incident illumination held fixed.")
