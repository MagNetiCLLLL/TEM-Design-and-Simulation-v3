"""Dimensioned sections of the image-side insert used by one projection."""
import hashlib
import json

import numpy as np
from matplotlib.patches import Rectangle, Wedge

from temsim.fem.image_column import BAND_CENTRES, CENTRES, DODECA, JOINT_CENTRES, REVISION, ROUND, sections
from temsim.fem.image_hex_fem import design
from temsim.paths import project_root


def draw_insert(figure, stage, ink, colors):
    """Draw only when the local hardware matches the calibrated field."""
    shield = stage.get("revision") == REVISION
    auxiliary = "auxiliary_hexapoles" in stage
    centres = BAND_CENTRES if auxiliary else JOINT_CENTRES if shield else CENTRES
    body = sections(shield=shield)
    hex_file = project_root()/"configs/physics/image_hex.json"
    if (hashlib.sha256(hex_file.read_bytes()).hexdigest() != stage["hex_sha256"]
            or hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != stage["round_sha256"]
            or stage["z_mm"] != centres or (shield and stage["dodecapole"] != DODECA)
            or (auxiliary and (not shield or stage["auxiliary_hexapoles"] != DODECA))):
        raise ValueError("Calibration and hardware differ")
    hexagon = design()
    iron, copper, return_iron, leg = colors
    air = ("HX1", "HX2", "DP") if auxiliary else ("DP",) if shield else ()
    grid = figure.add_gridspec(2, 2+len(air), height_ratios=(1, 1.25 if auxiliary else 2))
    overview = figure.add_subplot(grid[0, :])
    meridian = figure.add_subplot(grid[1, 0])
    transverse = figure.add_subplot(grid[1, 1])
    for axis in (overview, meridian, transverse):
        axis.set_facecolor(figure.get_facecolor())
        axis.tick_params(colors=ink, labelsize=8)
        axis.spines[:].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(color=ink, alpha=.10)
    overview.axhline(0, ls=":", color=ink, lw=.8)
    overview.set_xlim(min(centres.values())-24., max(centres.values())+24.)
    overview.set_ylim(-55., 55.)
    overview.set_yticks([])
    overview.set_xticks(list(centres.values()))
    overview.set_xlabel("Centre from emitting tip (mm)", fontsize=9, color=ink)

    def block(ax, z0, z1, r0, r1, color):
        ax.add_patch(Rectangle((z0, r0), z1-z0, r1-r0, color=color, lw=.5))
        ax.add_patch(Rectangle((z0, -r1), z1-z0, r1-r0, color=color, lw=.5))

    packs = dict(zip(ROUND, body["packs"].values(), strict=True))
    bore, radius = hexagon["tip_radius_mm"], hexagon["return_inner_mm"]
    for name, mid in centres.items():
        overview.text(mid, 39., name, color=ink, fontsize=9, weight="bold", ha="center")
        overview.text(mid, -39., f"{stage['currents_a'][name]:+.4g} A", ha="center", va="top",
                      fontsize=8, color=ink)
        if name in ROUND:
            pack, = packs[name]
            views = [(overview, 0.)]
            if name == "TL11":
                views.append((meridian, mid))
            for axis, origin in views:
                for part in ("-1", "1", "yoke"):
                    zr = np.asarray(body["iron"][name+part]["zr_mm"])
                    for sign in (-1., 1.):
                        axis.fill(zr[:, 0]-origin, zr[:, 1]*sign, color=return_iron if part == "yoke" else iron)
                if name == "TL11" and shield:
                    shell = np.asarray(body["iron"]["TL11shield"]["zr_mm"])
                    for sign in (-1., 1.):
                        axis.fill(shell[:, 0]-origin, shell[:, 1]*sign, color=ink, alpha=.65)
                block(axis, pack["start"]-origin, pack["stop"]-origin, pack["inner"], pack["outer"], copper)
        elif name in air:
            d = stage["dodecapole" if name == "DP" else "auxiliary_hexapoles"]
            block(overview, mid-d["end"], mid+d["end"], d["inner"], d["outer"], copper)
        else:
            # A longitudinal cut through a pole centre intersects both winding ends.
            h = hexagon["pole_half_length_mm"]
            left, right = hexagon["endcap_start_mm"], hexagon["endcap_stop_mm"]
            block(overview, mid-right, mid+right, radius, hexagon["return_outer_mm"], return_iron)
            block(overview, mid-h, mid+h, bore, radius, leg)
            for sign in (-1., 1.):
                block(overview, mid+sign*left, mid+sign*right, bore, radius, return_iron)
                a, b = hexagon["winding_end_mm"]
                block(overview, mid+sign*a, mid+sign*b, *hexagon["winding_radius_mm"], copper)

    angle = {name: 30.+np.degrees(stage["rotation_rad"][name]) for name in ("HP1", "HP2")}
    outer = hexagon["return_outer_mm"]
    transverse.set_xlim(-outer-2., outer+2.)
    transverse.set_ylim(-outer-2., outer+2.)
    transverse.add_patch(Wedge((0., 0.), outer, 0., 360., width=outer-radius, color=return_iron))
    for centre in angle["HP1"]+np.arange(6)*60.:
        half = hexagon["pole_half_angle_deg"]
        transverse.add_patch(Wedge((0., 0.), radius, centre-half, centre+half, width=radius-bore, color=leg))
        a, b = hexagon["winding_radius_mm"]
        for sign in (-1., 1.):
            lo, hi = sorted(centre+sign*np.array(hexagon["winding_side_deg"]))
            transverse.add_patch(Wedge((0., 0.), b, lo, hi, width=b-a, color=copper))
    title = "TL11 with outer shield" if shield else "TL11 longitudinal section"
    if auxiliary:
        title = "TL11\nwith outer shield"
    section = "HP1\ntransverse section" if auxiliary else "HP1 transverse section"
    for axis, title, x, y in ((meridian, title, "z from TL11 centre", "x"),
                              (transverse, section, "x", "y")):
        axis.set_aspect("equal")
        axis.set_title(title, color=ink, weight="bold", fontsize=10)
        axis.set_xlabel(x+" (mm)", color=ink, fontsize=9)
        axis.set_ylabel(y+" (mm)", color=ink, fontsize=9)
    winding = packs["TL11"][0]
    extra = ""
    for index, name in enumerate(air, 2):
        coil = figure.add_subplot(grid[1, index])
        coil.set_facecolor(figure.get_facecolor())
        coil.tick_params(colors=ink, labelsize=8)
        coil.spines[:].set_visible(False)
        coil.set_aspect("equal")
        coil.set_axisbelow(True)
        coil.grid(color=ink, alpha=.10)
        theta = np.linspace(0., 2*np.pi, 361)
        d = stage["dodecapole" if name == "DP" else "auxiliary_hexapoles"]
        radius = np.array([d["inner"], d["outer"]])
        rotation = stage["rotation_rad"][name]
        harmonic = 6 if name == "DP" else 3
        weight = np.sin(harmonic*((theta[:-1]+theta[1:])/2-rotation))
        coil.pcolormesh(np.outer(radius, np.cos(theta)), np.outer(radius, np.sin(theta)),
                        weight[None, :], cmap="RdBu_r", vmin=-1., vmax=1.)
        split = "\n" if auxiliary else "   ·   "
        coil.set_title(f"Air-core {name}{split}{np.degrees(rotation):.3f}°", color=ink, weight="bold", fontsize=10)
        coil.set_xlabel("x (mm)", color=ink, fontsize=9)
        coil.set_ylabel("y (mm)", color=ink, fontsize=9)
    if air:
        d = stage["dodecapole"]
        extra = (f"\n{', '.join(air)}   ·   {d['turns']} peak equivalent turns   ·   r = {d['inner']:g}–{d['outer']:g} mm"
                 "   ·   Winding clocking from +x   ·   Radial excitation per ampere, red positive and blue negative")
    return (f"TL11   ·   {winding['turns']} turns   ·   Copper pack r = {winding['inner']:g}–{winding['outer']:g} mm"
            f"     |     HP1 and HP2   ·   {hexagon['turns_per_pole']} turns per pole   ·   Bore radius {bore:g} mm"
            f"\nPole centre angles from +x   ·   HP1 {angle['HP1']:.3f}°   ·   HP2 {angle['HP2']:.3f}°"
            "     |     Green magnetic return   ·   Orange winding"+extra)
