"""Re-solve the projection hexapole and audit the image-corrector assembly.

The two finite hexapoles use the same mechanical drawing. Currents and
clocking angles are independent. The backward field of each unit is
evaluated on a large air domain without a transport window.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import betainc

from temsim.fem.image_column import CENTRES, ROUND, sections
from temsim.fem.image_hex_fem import design, solve_hex
from temsim.fem.profiles import load_profile, default_fem_profile
from temsim.fem.resources import limit_worker
from temsim.paths import project_root


def layout():
    """Check the axial assembly envelopes and clearances at the nominal positions."""
    d, spec = design(), sections()
    modules = []
    for key, z in sorted(CENTRES.items(), key=lambda item: item[1]):
        if key in ROUND:
            faces = np.vstack([row["zr_mm"] for name, row in spec["iron"].items() if name.startswith(key)])
            start, stop = faces[:, 0].min(), faces[:, 0].max()
            ir, outer = faces[:, 1].min(), faces[:, 1].max()
            pack = next(p[0] for p in spec["packs"].values() if p[0]["start"] < z < p[0]["stop"])
            turns = pack["turns"]
            if not (start < pack["start"] < pack["stop"] < stop and ir < pack["inner"] < pack["outer"] < outer):
                raise ValueError("Invalid transfer winding envelope")
        else:
            start, stop = z-d["endcap_stop_mm"], z+d["endcap_stop_mm"]
            ir, outer = d["tip_radius_mm"], d["return_outer_mm"]
            turns = d["turns_per_pole"]*d["pole_count"]
        gap = start-modules[-1]["end_mm"] if modules else None
        if (gap is not None and gap <= 0.) or ir <= 2.88:
            raise ValueError("Overlapping modules or interference at the liner radius")
        modules.append(dict(key=key, centre_mm=z, start_mm=float(start), end_mm=float(stop),
                            bore_radius_mm=float(ir), outer_radius_mm=float(outer),
                            total_turns=int(turns), prior_clearance_mm=gap))
    return modules


def record(field, offsets):
    """Numerically recover the maximum full-vector field across a sector."""
    angles = np.linspace(0., np.pi/6., 121)
    peak = {}
    for radius in (1., 2.5):
        values = field.bore_components(radius, angles, -np.asarray(offsets))
        peak[str(radius)] = np.max(np.linalg.norm(values, axis=2), axis=0).tolist()
    return dict(mesh_r_theta_z=list(field.potential.shape), unknowns=field.unknowns,
                relative_residual=field.relative_residual, outer_mm=float(field.z[-1]),
                upstream_offsets_mm=list(offsets), sector_peak_T_per_A=peak)


def optical_record(field):
    z, g = field.profile()
    window = betainc(6, 6, np.clip((20.-abs(z))/2., 0., 1.))
    # m=9 and m=15 are the first allowed non-fundamental multipoles.
    values = [float(field.harmonic(2.5, n)[0]) for n in (3, 9, 15)]
    return dict(peak_T_mm2_A=float(g.max()), integral_T_mm_A=float(trapezoid(g, z)),
                midplane_potential_harmonics_A={str(n): v for n, v in zip((3, 9, 15), values)},
                midplane_angular_field_ratios_r2p5mm={str(n): abs(n*v/(3.*values[0]))
                    for n, v in zip((9, 15), values[1:])},
                transport_window_mm=[18., 20.],
                discarded_absolute_fraction=float(trapezoid(abs(g)*(1.-window), z)/trapezoid(abs(g), z)),
                discarded_signed_fraction=float(trapezoid(g*(1.-window), z)/trapezoid(g, z)))


def bore_reduction(field):
    """Compare the fifth-degree potential used for tracking with a full bore continuation.

    Half-integer cosine modes implement the even midplane and odd outer
    boundary. Each mode obeys the exact regular radial Bessel solution.
    Angular orthogonality gives the integrated squared vector discrepancy.
    """
    from scipy.fft import dct, idct, dst
    from scipy.interpolate import CubicSpline
    from scipy.special import ive
    from temsim.magnetic_materials import MU0
    reference = 2.5
    step = .0125
    z = np.arange(0., field.z[-1], step)
    k = np.pi*(np.arange(len(z))+.5)/field.z[-1]
    orders = (3, 9, 15)
    scale = {}
    for order in orders:
        values = field.harmonic(reference, order)
        smooth = CubicSpline(field.z, values, bc_type=((1, 0.), (2, 0.)))
        scale[order] = -1000.*MU0*dct(smooth(z), type=3)/ive(order, k*reference)
    grid, g = field.profile()
    window = betainc(6, 6, np.clip((20.-abs(grid))/2., 0., 1.))
    spline = CubicSpline(grid, g*window, extrapolate=False)
    g, first, second, third = [np.nan_to_num(spline(z, j)) for j in range(4)]

    def components(radius, order):
        scaled = scale[order]*np.exp(k*(radius-reference))
        potential = scaled*ive(order, k*radius)
        tangential = -order*potential/radius
        radial = scaled*k*ive(order-1, k*radius)+tangential
        dz = -dst(k*potential, type=2)/(2.*len(z))
        return np.stack((idct(radial, type=3), idct(tangential, type=3), np.r_[0., dz[:-1]]))

    def norm2(values):
        return np.sum(values[:, 1:]**2) + .5*np.sum(values[:, 0]**2)

    result = {}
    for r in (.05, .068, .1, .13, .25, .5, 1., 2.):
        reduced = np.stack(((g-5.*r*r*second/48.)*r*r, -(g-r*r*second/16.)*r*r,
                            (first-r*r*third/16.)*r**3/3.))
        full = components(r, 3)
        extra = sum(norm2(components(r, n)) for n in orders[1:])
        result[str(r)] = dict(relative_vector_L2=float(np.sqrt((norm2(full-reduced)+extra)/(norm2(full)+extra))),
                              relative_m9_m15_L2=float(np.sqrt(extra/(norm2(full)+extra))))
    return dict(measurement_radius_mm=reference, harmonics=list(orders), axial_step_mm=step,
                norm="Integrated over angle and z at each listed radius. Includes the transport taper.",
                at_radius_mm=result)


def analyse(path):
    sample = load_profile(default_fem_profile())["specimen_upper_surface_z_mm"]
    hp = ("HP1", "HP2")
    distances = [CENTRES[tag]-sample for tag in hp]
    data = dict(schema="image-hexapole-verification-v1", modules=layout(), geometry=design(),
                specimen_z_mm=sample, hp_order=list(hp), specimen_offsets_mm=distances,
                input_sha256=hashlib.sha256((project_root()/"configs/physics/image_hex.json").read_bytes()).hexdigest(),
                scope="Q1 finite elements in r, theta and z. Ideal alternating radial windings. "
                      "Sixfold antisymmetry and midplane reflection are exact. "
                      "360-degree sector maxima are sampled on one 30-degree sector at 121 azimuths. "
                      "Each module is solved in isolation. No other ferromagnets, remanence, "
                      "manufacturing errors or asymmetric winding leads are included. "
                      "No longitudinal mask is applied to leakage.")
    archive = {}
    for label, scale, outer, shield in (
            ("nominal", 1., 200., True), ("fine", 1.5, 200., True),
            ("far_small", 1., 1600., True), ("far", 1., 3000., True),
            ("far_fine", 1.25, 3000., True), ("open_ends", 1., 3000., False)):
        field = solve_hex(scale, outer, shield=shield)
        near = [0., 5., 10., 15., 18., 20., 22., 24., 30., 50., 80., 120.]
        row = data[label] = record(field, near if outer == 200. else near+distances)
        row.update(optical_record(field), mesh_scale=scale, endcaps=shield)
        if label in ("nominal", "fine", "far_fine"):
            for key in ("r", "theta", "z", "potential"):
                archive[label+"_"+key] = getattr(field, key)
        if label in ("nominal", "fine"):
            archive[label+"_z_mm"], archive[label+"_g"] = field.profile()
            row["transport_check"] = bore_reduction(field)
        if label in ("far_fine", "open_ends"):
            archive["leak_z_mm"] = np.geomspace(11., max(distances)*1.15, 512)
            profile = record(field, archive["leak_z_mm"])["sector_peak_T_per_A"]
            for radius in profile:
                archive[label+"_peak_r"+radius] = np.array(profile[radius])
        print(label, row["unknowns"], row["peak_T_mm2_A"], row["integral_T_mm_A"],
              row["sector_peak_T_per_A"]["2.5"][-2:], flush=True)
    np.savez_compressed(path/"field.npz", **archive)
    data["field_sha256"] = hashlib.sha256((path/"field.npz").read_bytes()).hexdigest()
    (path/"verification.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    return data, archive


INK = "#142940"
STEEL = "#526d87"
POLE = "#a3b9ca"
CAP = "#6f8e9a"
COPPER = "#dc7326"
TEAL = "#007d78"


def draw_section(ax, row, offset, d, spec):
    """Meridional cuts through the pole centres of each stage."""
    from matplotlib.patches import Rectangle, Polygon
    key, z = row["key"], row["centre_mm"]-offset
    def box(x, y, w, h, colour):
        ax.add_patch(Rectangle((x, y), w, h, fc=colour, ec=INK, lw=.5))
    for sign in (-1, 1):
        if key in ROUND:
            for name, block in spec["iron"].items():
                if name.startswith(key):
                    vertices = np.asarray(block["zr_mm"])*[1., sign]-[offset, 0.]
                    ax.add_patch(Polygon(vertices, fc=STEEL if name.endswith("yoke") else POLE, ec=INK, lw=.5))
            pack = next(g[0] for g in spec["packs"].values() if g[0]["start"] < z+offset < g[0]["stop"])
            box(pack["start"]-offset, sign*pack["inner"], pack["stop"]-pack["start"],
                sign*(pack["outer"]-pack["inner"]), COPPER)
        else:
            tip, ri, ro = d["tip_radius_mm"], d["return_inner_mm"], d["return_outer_mm"]
            ph, cap, end = d["pole_half_length_mm"], d["endcap_start_mm"], d["endcap_stop_mm"]
            a, b = d["winding_radius_mm"]
            e, f = d["winding_end_mm"]
            box(z-end, sign*ri, 2.*end, sign*(ro-ri), STEEL)
            box(z-ph, sign*tip, 2.*ph, sign*(ri-tip), POLE)
            for side in (-1, 1):
                box(z+side*cap, sign*tip, side*(end-cap), sign*(ri-tip), CAP)
                box(z+side*e, sign*a, side*(f-e), sign*(b-a), COPPER)


def sides(ax, title):
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=12, fontweight="bold", loc="left", color=INK, pad=10)
    ax.tick_params(labelsize=8, colors=INK, length=3)
    for b in ax.spines.values():
        b.set_color("#b2c3d0")
    ax.set_axisbelow(True)
    ax.grid(alpha=.18)


def assembly(data, target):
    from matplotlib.figure import Figure
    from matplotlib.patches import Circle, Wedge, Patch
    fig = Figure(figsize=(15., 10.), facecolor="white")
    fig.text(.045, .954, "Image-side corrector   /   Magnetic assembly", fontsize=19,
             fontweight="bold", color=INK)
    legend = [Patch(fc=c, label=label) for c, label in ((STEEL, "Return yoke"), (POLE, "Pole"),
                                                          (CAP, "Endcap"), (COPPER, "Winding pack"))]
    fig.legend(handles=legend, loc="upper right", bbox_to_anchor=(.965, .98),
               ncol=4, frameon=False, fontsize=10)
    fig.text(.045, .925, "Equal axial and radial scale within each view    ·    All dimensions in mm    ·    Magnetic bodies only",
             color=STEEL, fontsize=11)
    d, spec = data["geometry"], sections()
    modules = data["modules"]
    x0, x1 = modules[0]["start_mm"]-10., modules[-1]["end_mm"]+10.
    for top in (True, False):
        ax = fig.add_axes([.055, .694 if top else .455, .89, .201])
        sides(ax, "A   Exterior, beam travels to the right" if top else "B   Longitudinal cut through each pole pair")
        ax.set_xlim(x0, x1)
        ax.set_ylim(-34., 42. if top else 34.)
        ax.set_xticks([m["centre_mm"] for m in modules])
        ax.set_ylabel("Transverse offset", fontsize=9)
        if not top:
            ax.set_xlabel("Axial distance from emitting tip", fontsize=10)
        ax.axhline(0., color=TEAL, lw=.8, ls="--")
        for row in modules:
            if top:
                y = row["outer_radius_mm"]
                x = np.linspace(-1., 1., 150)
                v = np.array([.32, .43, .54]) if row["key"] in ROUND else np.array([.13, .40, .42])
                colours = v[None, None, :]*(1+.48*np.cos(x[:, None, None]*2.8-.65))
                ax.imshow(colours, extent=(row["start_mm"], row["end_mm"], -y, y), zorder=3, aspect="equal")
                ax.text(row["centre_mm"], 32., row["key"], fontsize=10, ha="center", color=INK, fontweight="bold")
            else:
                draw_section(ax, row, 0., d, spec)
    names = ("C   Six poles, endcap removed", "D   Hexapole through a pole", "E   Transfer lens")
    notes = ("Ø56 return  ·  6 × 80 turns", "22 long  ·  12 pole length  ·  Ø8 bore",
             "Ø57 return  ·  4 gap  ·  300 turns")
    for j, name in enumerate(names):
        ax = fig.add_axes([.047+.31*j, .062, .282, .306])
        sides(ax, name)
        ax.set_xlim(-31., 31.)
        ax.set_ylim(-31., 31.)
        ax.set_xticks(np.arange(-30, 31, 10))
        ax.set_yticks(np.arange(-30, 31, 10))
        ax.set_xlabel(notes[j], fontsize=10)
        if j:
            row = next(m for m in modules if m["key"] == ("HP1" if j == 1 else "TL21"))
            ax.axhline(0, color=TEAL, lw=.8, ls="--")
            draw_section(ax, row, row["centre_mm"], d, spec)
            continue
        tip, ri, ro = d["tip_radius_mm"], d["return_inner_mm"], d["return_outer_mm"]
        ax.add_patch(Wedge((0., 0.), ro, 0., 360., width=ro-ri, fc=STEEL, ec=INK, lw=.7))
        a, b = d["winding_radius_mm"]
        p = d["pole_half_angle_deg"]
        for i in range(6):
            theta = 30.+60.*i
            ax.add_patch(Wedge((0., 0.), ri, theta-p, theta+p, width=ri-tip, fc=POLE, ec=INK, lw=.7))
            for s in (-1, 1):
                lo, hi = sorted(theta+s*v for v in d["winding_side_deg"])
                ax.add_patch(Wedge((0., 0.), b, lo, hi, width=b-a, fc=COPPER, ec=INK, lw=.7))
            xy = np.exp(1j*np.deg2rad(theta))*13.
            ax.text(xy.real, xy.imag, "S" if i%2 == 0 else "N", fontsize=10,
                    fontweight="bold", color=INK, ha="center", va="center")
        ax.add_patch(Circle((0., 0.), 2.88, ec=TEAL, fc="none", lw=1.))
    fig.savefig(target, dpi=145)


def bore_map(archive, radius):
    """Midplane field in the vacuum bore from the 3-D nodal potential, with +30° clocking."""
    from scipy.interpolate import RectBivariateSpline
    r, theta, phi = (archive["fine_"+key] for key in ("r", "theta", "potential"))
    inside = r <= radius
    values = phi[inside, :, 0]
    # Smooth angular derivatives across both reflection planes.
    angles = np.r_[-theta[:0:-1], theta, np.pi/3.-theta[-2::-1]]
    values = np.c_[values[:, :0:-1], values, -values[:, -2::-1]]
    spline = RectBivariateSpline(r[inside], angles, values)
    points = np.linspace(-radius, radius, 201)
    x, y = np.meshgrid(points, points)
    rad, angle = np.hypot(x, y), np.arctan2(y, x)
    sector = np.floor(angle/(np.pi/3.))
    local = angle-(sector+.5)*(np.pi/3.)
    from temsim.magnetic_materials import MU0
    factor = -1.e6*MU0*(-1.)**sector
    br = factor*spline.ev(rad, abs(local), dx=1)
    bt = factor*np.sign(local)*spline.ev(rad, abs(local), dy=1)/np.maximum(rad, 1.e-9)
    vector = (br+1j*bt)*np.exp(1j*angle)
    vector[rad > radius] = np.nan
    vector[rad == 0.] = 0.
    return x, y, vector


def field_plot(data, archive, target):
    from matplotlib.figure import Figure
    from matplotlib.ticker import ScalarFormatter
    fig = Figure(figsize=(14., 8.1), facecolor="white")
    fig.text(.055, .927, "Image hexapole   /   3D magnetostatic FEM", fontsize=19, fontweight="bold", color=INK)
    fig.text(.055, .886, "Single module at 1 A per winding    ·    80 turns per pole    ·    Linear iron    ·    No axial clipping",
             color=STEEL, fontsize=11)
    field = fig.add_axes([.065, .224, .348, .54])
    profile = fig.add_axes([.545, .563, .403, .232])
    leakage = fig.add_axes([.545, .167, .403, .248])
    for ax, label in zip((field, profile, leakage), ("A   Midplane in the 8 mm bore",
                         "B   Normal hexapole coefficient", "C   Backward leakage, sector peak"), strict=True):
        ax.set_title(label, fontsize=12, fontweight="bold", loc="left", color=INK, pad=10)
        ax.tick_params(labelsize=9, colors=INK, length=3)
        for b in ax.spines.values():
            b.set_color("#b2c3d0")
    x, y, vec = bore_map(archive, data["geometry"]["tip_radius_mm"])
    field.set_aspect("equal")
    shade = field.pcolormesh(x, y, abs(vec), cmap="viridis", shading="auto", vmin=0., vmax=85.)
    i = np.s_[4::8, 4::8]
    arrows = vec[i]/np.maximum(1., np.nan_to_num(abs(vec[i])))
    field.quiver(x[i], y[i], arrows.real, arrows.imag, color="white", scale=28., pivot="mid", width=.003)
    field.set_xlabel("x  (mm)")
    field.set_ylabel("y  (mm)")
    bar = fig.colorbar(shade, cax=fig.add_axes([.114, .12, .25, .015]), orientation="horizontal", extend="max")
    bar.set_label("Transverse flux density  (mT/A)")
    for label, color, style in (("nominal", COPPER, "-"), ("fine", INK, "--")):
        profile.plot(archive[label+"_z_mm"], 1000.*archive[label+"_g"], color=color, ls=style,
                     label=f"{data[label]['unknowns']:,} DOF", lw=2 if label == "nominal" else 1.2)
    profile.set_xlim(-18., 18.)
    profile.set_xlabel("Offset from centre  (mm)")
    profile.set_ylabel("G  (mT/mm²/A)")
    profile.legend(frameon=False, loc="center right", fontsize=9)
    for radius, colour in (("2.5", TEAL), ("1.0", INK)):
        leakage.loglog(archive["leak_z_mm"], archive["far_fine_peak_r"+radius],
                       lw=1.8, color=colour, label=f"r = {radius} mm")
        leakage.scatter(data["specimen_offsets_mm"], data["far_fine"]["sector_peak_T_per_A"][radius][-2:],
                        color=colour, s=28., ec="white", lw=.5, zorder=3)
    leakage.loglog(archive["leak_z_mm"], archive["open_ends_peak_r2.5"], color=COPPER,
                   lw=1.2, ls="--", label="No endcaps, r = 2.5 mm")
    for tag, distance in zip(data["hp_order"], data["specimen_offsets_mm"], strict=True):
        leakage.axvline(distance, color=STEEL, lw=.7, ls=":")
        leakage.text(distance, 4.e-9, tag, va="center", ha="center", color=STEEL,
                     rotation=90., fontsize=9, bbox=dict(fc="white", ec="none", pad=1))
    leakage.set_xlim(10., 800.)
    leakage.set_ylim(1.e-18, .04)
    leakage.set_xticks([10, 20, 50, 100, 200, 500])
    leakage.get_xaxis().set_major_formatter(ScalarFormatter())
    leakage.set_xlabel("Distance upstream of each centre  (mm)")
    leakage.set_ylabel("|B|  (T/A)")
    leakage.legend(frameon=False, loc="lower left", fontsize=9)
    for ax in (profile, leakage):
        ax.grid(alpha=.18)
    fig.text(.545, .057, "Dots show the specimen plane. Ideal symmetry cancels the on-axis field.",
             fontsize=9.5, color=STEEL)
    fig.text(.545, .034, "Adjacent iron, winding errors and feed leads are outside this model.",
             fontsize=9.5, color=STEEL)
    fig.savefig(target, dpi=145)


def driven_bound(data, currents):
    """Conservative sum over the two isolated azimuthal peaks at the specimen."""
    source = data["far_fine"]["sector_peak_T_per_A"]
    if len(currents) != 2 or not np.isfinite(currents).all():
        raise ValueError("Supply finite HP1 and HP2 currents in A")
    return dict(currents_A=dict(zip(data["hp_order"], currents, strict=True)),
                sum_of_sampled_sector_maxima_T={
                    radius: float(abs(np.asarray(currents)) @ values[-2:]) for radius, values in source.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path, help="Fresh output directory")
    parser.add_argument("--currents", nargs=2, metavar=("HP1", "HP2"), type=float,
                        help="Optional imaging currents in A for the isolated-module leakage estimate")
    args = parser.parse_args()
    limit_worker()
    args.out.mkdir(parents=True, exist_ok=False)
    data, archive = analyse(args.out)
    assembly(data, args.out/"assembly.png")
    field_plot(data, archive, args.out/"field.png")
    if args.currents is not None:
        bound = driven_bound(data, args.currents)
        (args.out/"driven.json").write_text(json.dumps(bound, indent=2, allow_nan=False)+"\n", encoding="utf8")


if __name__ == "__main__":
    main()
