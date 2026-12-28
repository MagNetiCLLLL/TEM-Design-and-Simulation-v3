"""Dimensioned sections of the image-side insert used by one projection."""
import hashlib
import json

import numpy as np
from matplotlib.patches import Rectangle, Wedge

from temsim.fem.image_column import CENTRES, ROUND, sections
from temsim.fem.image_hex_fem import design
from temsim.paths import project_root


def draw_insert(figure, stage, ink, colors):
    """Draw only when the local hardware matches the calibrated field."""
    body = sections()
    hex_file = project_root()/"configs/physics/image_hex.json"
    if (hashlib.sha256(hex_file.read_bytes()).hexdigest() != stage["hex_sha256"]
            or hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest() != stage["round_sha256"]
            or stage["z_mm"] != CENTRES):
        raise ValueError("Calibration and hardware differ")
    hexagon = design()
    iron, copper, return_iron, leg = colors
    grid = figure.add_gridspec(2, 2, height_ratios=(1, 2))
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
    overview.set_xlim(min(CENTRES.values())-22., max(CENTRES.values())+22.)
    overview.set_ylim(-47., 47.)
    overview.set_yticks([])
    overview.set_xticks(list(CENTRES.values()))
    overview.set_xlabel("Centre from emitting tip (mm)", fontsize=9, color=ink)

    def block(ax, z0, z1, r0, r1, color):
        ax.add_patch(Rectangle((z0, r0), z1-z0, r1-r0, color=color, lw=.5))
        ax.add_patch(Rectangle((z0, -r1), z1-z0, r1-r0, color=color, lw=.5))

    packs = dict(zip(ROUND, body["packs"].values(), strict=True))
    bore, radius = hexagon["tip_radius_mm"], hexagon["return_inner_mm"]
    for name, mid in CENTRES.items():
        overview.text(mid, 32., name, color=ink, fontsize=9, weight="bold", ha="center")
        overview.text(mid, -32., f"{stage['currents_a'][name]:+.4g} A", ha="center", va="top",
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
                block(axis, pack["start"]-origin, pack["stop"]-origin, pack["inner"], pack["outer"], copper)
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
    for axis, title, x, y in ((meridian, "TL11 longitudinal section", "z from TL11 centre", "x"),
                              (transverse, "HP1 transverse section", "x", "y")):
        axis.set_aspect("equal")
        axis.set_title(title, color=ink, weight="bold", fontsize=10)
        axis.set_xlabel(x+" (mm)", color=ink, fontsize=9)
        axis.set_ylabel(y+" (mm)", color=ink, fontsize=9)
    winding = packs["TL11"][0]
    return (f"TL11   ·   {winding['turns']} turns   ·   Copper pack r = {winding['inner']:g}–{winding['outer']:g} mm"
            f"     |     HP1 and HP2   ·   {hexagon['turns_per_pole']} turns per pole   ·   Bore radius {bore:g} mm"
            f"\nPole centre angles from +x   ·   HP1 {angle['HP1']:.3f}°   ·   HP2 {angle['HP2']:.3f}°"
            "     |     Green magnetic return   ·   Orange winding")
