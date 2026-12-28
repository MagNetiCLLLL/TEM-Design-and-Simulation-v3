"""Engineering sections and measured magnetic fields. All views use local z."""
from __future__ import annotations

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.colors import LogNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Polygon

from temsim.fem.dual_gap_check import BASE, CONTROL, DESIGN

INK = "#102c40"
STEEL = "#40617b"
GRAY = "#63798c"
TEAL = "#007d79"
SHADE = "#e5edf2"
ORANGE = "#bb5017"


def _page(title, subtitle, height):
    f = Figure(figsize=(12.6, height), dpi=165, facecolor="white")
    FigureCanvasAgg(f)
    f.text(.06, 1-.54/height, title, color=INK, weight="bold", fontsize=20)
    f.text(.06, 1-.87/height, subtitle, color=GRAY, fontsize=11)
    return f


def _frame(ax):
    ax.tick_params(length=3, color="#9aafbb", labelsize=9.5, labelcolor=GRAY)
    for key, edge in ax.spines.items():
        edge.set_visible(key in ("left", "bottom"))
        edge.set_color("#b7c9d3")
    ax.set_xlim(0, 300)
    ax.set_xticks(np.arange(0., 301., 50.))
    ax.set_axisbelow(True)


def _color(k):
    if k.startswith("winding"):
        return "#e59952"
    if k.startswith("spacer") or k == "separator":
        return "#f6cf70"
    if k.startswith("housing") or k == "liner":
        return "#bdcdd8"
    if k == "midplate":
        return "#00a599"
    if k.startswith("pole"):
        return "#1e4361"
    return STEEL


def _section(ax, parts, gaps, main):
    _frame(ax)
    ax.set_ylim(-96 if main else 0., 96.)
    ax.set_aspect("equal", adjustable="box")
    ax.set_yticks([-90, -60, -30, 0, 30, 60, 90] if main else [0, 30, 60, 90])
    ax.set_ylabel("Radius  (mm)" if not main else "Transverse position  (mm)", color=GRAY)
    for a, b in gaps:
        ax.axvspan(a, b, color="#d0f5ed", lw=0)
    for s in parts:
        for sign in ((-1., 1.) if main else (1.,)):
            zr = np.asarray(s.shape["section_zr_mm"]) * [1., sign]
            ax.add_patch(Polygon(zr, fc=_color(s.key), ec="#153347", lw=.58))
    for x, name in ((50, "C1    300 turns"), (200, "C2    540 turns")):
        ax.text(x, 63, name, color="#502808", weight="bold", fontsize=10.5,
                ha="center", va="center")
    for a, b in gaps:
        ax.plot([(a+b)/2]*2, [-42 if main else 0, 42], "--", color=TEAL, lw=1.)
        ax.text((a+b)/2, 19., f"{(a+b)/2:g}", color=INK, weight="bold",
                ha="center", va="center", fontsize=10)
    if main:
        ax.annotate("Beam", (294, 0), (256, 0), fontsize=9, weight="bold", color=INK,
                    va="center", arrowprops=dict(arrowstyle="->", color=INK))
        for x, label, end in ((50, "Ø20 bore", 10), (200, "Ø22 bore", 11)):
            ax.annotate(label, (x, -end), (x, -64), color=INK, weight="bold",
                        ha="center", va="center", fontsize=10,
                        arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.15))
        ax.annotate("5 mm return plate", (100, 63), (116, 103), ha="left",
                    fontsize=10, color=TEAL, weight="bold", annotation_clip=False,
                    arrowprops=dict(arrowstyle="-|>", lw=1.2, color=TEAL,
                                    connectionstyle="angle,angleA=180,angleB=90,rad=3"))


def section_figure(path, cases):
    f = _page("C1 / C2    |    Dual-gap cartridge",
              "Longitudinal section at equal scale    ·    One 300 mm barrel    ·    Beam travels left to right", 9.9)
    ax = f.add_axes([.071, .376, .58, .476])
    _section(ax, cases[DESIGN], ((40, 60), (190, 210)), True)
    ax.tick_params(bottom=False, labelbottom=False)
    ax.spines["bottom"].set_visible(False)
    ax.text(0, 103, "B   /   Two gaps", color=INK, weight="bold", fontsize=12)
    old = f.add_axes([.071, .071, .58, .238])
    _section(old, cases[BASE], ((90, 110),), False)
    old.text(0, 103, "tecnai   /   Shared gap   ·   upper half", color=INK, weight="bold", fontsize=11)
    old.set_xlabel("Local axial position  z  (mm)", color=GRAY)
    x = .685
    f.text(x, .806, "RETAINED ENVELOPE", fontsize=10, color=TEAL, weight="bold")
    for j, (key, value) in enumerate((("Outer shell", "Ø180 mm"), ("Inner barrel", "Ø90.75 / 60 mm"),
                                    ("Liner OD / ID", "Ø19.2 / 5.76 mm"), ("Coil radii", "48 – 78 mm"))):
        y = .758 - j*.038
        f.text(x, y, key, color=GRAY, fontsize=10)
        f.text(.95, y, value, ha="right", color=INK, weight="bold", fontsize=10)
    f.text(x, .579, "SECTION KEY", fontsize=10, color=TEAL, weight="bold")
    handles = [Patch(fc=_color(k), ec="none", label=v) for k, v in [
        ("winding", "Copper winding pack"), ("pole", "Tapered pole pieces"),
        ("middle", "Carriers, yokes and end plates"), ("midplate", "Central magnetic return"),
        ("spacer", "Nonmagnetic register ring"), ("liner", "Outer shell and vacuum tube")]]
    f.legend(handles=handles, loc="upper left", bbox_to_anchor=(x, .562), frameon=False,
             labelspacing=.78, fontsize=10.5, handlelength=1.4, borderaxespad=0, labelcolor=INK)
    f.text(x, .29, "POLE FACES", fontsize=10, color=TEAL, weight="bold")
    for i, note in enumerate(("C1     z = 40 – 60 mm", "C2     z = 190 – 210 mm",
                              "Original     z = 90 – 110 mm")):
        f.text(x, .245-.039*i, note, fontsize=10.5, color=INK)
    f.text(x, .073, "Engineering reconstruction\nDimensions are in millimetres.", color=GRAY,
           linespacing=1.55, fontsize=10)
    f.savefig(path)



def response_figure(path, summary, z, curves):
    f = _page("Where each coil acts",
              "Native on-axis FEM field    ·    One winding at +1 A, the other at 0 A    ·    Same vertical scale in each panel", 8.15)
    results = next(run["results"] for run in summary["runs"]
                   if run["pitch_mm"] == .5 and run["exterior_mm"] == 170.)
    for j, (key, title) in enumerate(((BASE, "Original  /  tecnai"), (CONTROL, "Two gaps, return plate removed"),
                                      (DESIGN, "B  /  Two gaps with central return"))):
        ax = f.add_axes([.076, .65-j*.255, .61, .178])
        ax.text(0, 1.06, title, fontsize=11.5, weight="bold", transform=ax.transAxes, color=INK)
        _frame(ax)
        ax.grid(axis="y", color=SHADE, lw=.8)
        for x in ([100.] if key == BASE else summary["stations_local_mm"]):
            ax.axvspan(x-10, x+10, color="#e4f4f1", lw=0, zorder=0)
        for i, c in enumerate([TEAL, ORANGE]):
            ax.plot(z, curves[key][i], color=c, lw=2.05, ls="-" if i == 0 else (0, (5, 2)))
        ax.set_ylim(-1, 31)
        ax.set_yticks([0, 10, 20, 30])
        ax.set_ylabel("Bz   (mT)", color=GRAY)
        if j == 2:
            ax.set_xlabel("Distance from the cartridge entrance  (mm)", color=GRAY, labelpad=5.)
        row = results[key]
        y = .777-j*.255
        f.text(.725, y, "Axial shape cosine", fontsize=10.5, color=GRAY)
        f.text(.945, y, f'{row["axial_cosine"]:.6f}', color=INK, weight="bold", ha="right", fontsize=11)
        f.text(.725, y-.037, "Field condition no.", fontsize=10.5, color=GRAY)
        f.text(.945, y-.037, f'{row["axial_condition"]:,.3f}', color=INK, weight="bold", ha="right", fontsize=11)
        for i, c in enumerate([TEAL, ORANGE]):
            f.text(.725, y-.082-i*.033, f'C{i+1} peak     {row["peak_mT_per_A"][i]:.2f} mT'
                   f' at {row["peak_local_mm"][i]:g} mm', color=c, fontsize=10.6)
    f.legend(handles=[Line2D([], [], lw=2.5, color=TEAL, label="C1 only"),
                      Line2D([], [], lw=2.5, ls="--", color=ORANGE, label="C2 only")],
             bbox_to_anchor=(.95, .902), loc="upper right", ncol=2, frameon=False,
             fontsize=11, labelcolor=INK, borderaxespad=0)
    f.text(.076, .028, "Shaded bands mark the pole gaps.   |   Profiles sampled every 0.05 mm.   |   No field windows applied.",
           color=GRAY, fontsize=10)
    f.savefig(path)


def flux_figure(path, cases, maps):
    f = _page("Magnetic flux in the dual-gap assembly",
              "Linear FEM    ·    Positive-radius half section    ·    White curves follow constant poloidal flux", 9.35)
    colors = LogNorm(vmin=.01, vmax=500.)
    for i, solution in enumerate(maps):
        ax = f.add_axes([.068, .508-.395*i, .80, .327])
        _frame(ax)
        ax.set_ylim(0, 95)
        ax.set_aspect("equal")
        ax.set_ylabel("Radius  r  (mm)", color=GRAY)
        ax.set_yticks([0, 15, 30, 45, 60, 75, 90])
        if i:
            ax.set_xlabel("Distance from the cartridge entrance  (mm)", color=GRAY)
        ax.text(0, 1.042, "C1   +1 A      /      C2   0 A" if i == 0 else "C1   0 A      /      C2   +1 A",
                fontsize=11.5, weight="bold", transform=ax.transAxes, color=INK)
        r, z = solution.r_m*1000., solution.z_m*1000.
        b = np.hypot(solution.br_t, solution.bz_t) * 1000.
        mesh = ax.pcolormesh(z, r, b, norm=colors, cmap="inferno", shading="gouraud", rasterized=True)
        # For an axisymmetric field, 2*pi*r*Aphi is the flux through the disk of radius r.
        psi = 2*np.pi*solution.r_m[:, None]*solution.a_phi_tm
        levels = np.linspace(.02, .98, 13)*psi.max()
        ax.contour(z, r, psi, levels=levels, colors="white", linewidths=.58, alpha=.84)
        for s in cases[DESIGN]:
            ax.add_patch(Polygon(s.shape["section_zr_mm"], fill=False, lw=.62, ec="#93d5f4", alpha=.92))
        for x, label in ((50., "G1"), (200., "G2")):
            ax.text(x, 36., label, color="white", size=9, va="center", ha="center",
                    bbox=dict(facecolor="#101827", alpha=.88, pad=2., edgecolor="none"))
    cb = f.colorbar(mesh, cax=f.add_axes([.899, .127, .015, .692]),
                    ticks=[.01, .1, 1., 10., 100., 500.], format="%g", extend="both")
    cb.ax.tick_params(labelsize=9, colors=GRAY)
    cb.outline.set_visible(False)
    cb.ax.set_title("|B| (mT)", fontsize=10, pad=12, color=INK)
    f.text(.068, .021, "Blue outlines show material boundaries.   |   Common logarithmic scale.   |   No hard-edge clipping.",
           color=GRAY, fontsize=10)
    f.savefig(path)


def draw(destination, summary, cases, z, curves, maps):
    section_figure(destination / "section.png", cases)
    response_figure(destination / "response.png", summary, z, curves)
    flux_figure(destination / "flux.png", cases, maps)
