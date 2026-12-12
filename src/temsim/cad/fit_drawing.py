"""Meridional sections through the installed and revised CAD solids at Y = 0."""

from temsim.cad.fit_trials import c3_trial, holder_trial
from temsim.cad.mesh import _manifold


def draw_trials(rows, report, path):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from matplotlib.figure import Figure
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch, Rectangle

    ink, teal, red = "#17344a", "#00695c", "#cb353b"
    colours = ("#6686a7", "#eca96a", "#f5d676", "#9ac5bd", "#b9c9d4")
    fig = Figure(figsize=(14, 8.35), dpi=130)
    FigureCanvasAgg(fig)

    def label(x, y, title, size=11, colour=ink, bold=False):
        fig.text(x, y, title, color=colour, fontsize=size, va="center", weight="bold" if bold else "normal")

    def paint(ax, solid, colour):
        # After the rotation the cutting plane is Y = 0 and the ordinate is -Z.
        paths = [Path([*points, points[0]], closed=True)
                 for points in solid.rotate((90., 0., 0.)).slice(0.).to_polygons()]
        if paths:
            ax.add_patch(PathPatch(Path.make_compound_path(*paths), facecolor=colour,
                                   edgecolor=ink, linewidth=.65))

    label(.045, .949, "Mechanical interference checks", 22, bold=True)
    label(.59, .949, "C3 + Probe Corrector     /     Local X and Z in mm     /     Y = 0", 11, teal)
    for x, name, colour in zip((.045, .207, .368, .491, .597, .813),
                                ("Magnetic return", "Copper layers", "Insulation", "Shaft", "Housing and port", "Overlap"),
                                (*colours, red)):
        fig.add_artist(Rectangle((x, .883), .017, .021, transform=fig.transFigure, facecolor=colour))
        label(x+.023, .894, name, 10)
    label(.045, .818, "01    C3 winding seat", 15, bold=True)
    label(.545, .818, "02    Side-entry sample holder", 15, bold=True)
    for j, (name, build) in enumerate((("C3-seats", c3_trial), ("Objective-access", holder_trial))):
        orig, trial, info = build(rows)
        left = .045 + .5*j
        if j == 0:
            z = rows["condenser_lens_3_end_plates"]["local_start_z_mm"]
            xr, zr = (44., 83.), (z-1, z+12)
            legend = ("Upper cooling plate and insulation occupy the same volume as iron.",
                      f"Both ends recessed. Radial allowance {info['radial_allowance_mm']:.2f} mm per side.")
        else:
            z = info["axis_z_mm"]
            xr, zr = (64., 103.), (z-9, z+9)
            legend = ("The outer shell has a port, but the magnetic bridge blocks the shaft.",
                      f"Single-sided Ø{info['port_diameter_mm']:g} mm port. Radial shaft clearance {info['shaft_clearance_mm']:.2f} mm.")
        for i, solids in enumerate((orig, trial)):
            base = .456 if i == 0 else .091
            states = ("INSTALLED", "CANDIDATE") if j == 0 else ("ORIGINAL", "INSTALLED CAD")
            label(left, base+.303, states[i], 10, teal if i else red, True)
            label(left, base+.268, legend[i], 10)
            ax = fig.add_axes([left+.036, base, .393, .236], aspect="equal", facecolor="#f4f7fa")
            ax.set(xlim=xr, ylim=(-zr[1], -zr[0]))
            ax.yaxis.set_major_formatter(lambda v, _: f"{-v:g}")
            ax.tick_params(labelsize=8, length=3, colors="#476072")
            for edge in ax.spines.values():
                edge.set_color("#69889e")
            scene = {}
            for s in solids:
                body = _manifold(s.shape, 128)
                scene[s.key+"/"+s.region] = body
                colour = (colours[3] if s.region == "shaft" else
                          colours[2] if "insulation" in s.region else
                          colours[1] if "cooling" in s.region or s.region == "pack" else
                          colours[4] if s.key in {"sample_stage", "objective_lens_housing",
                                                  "condenser_lens_3_housing"} else colours[0])
                paint(ax, body, colour)
            if not i:
                for row in report[name]["existing"]:
                    a, b = row["pair"]
                    paint(ax, scene[a] ^ scene[b], red)
    label(.045, .027, "Upper C3 seat shown. The lower seat has the same recess. Hard-Edge models the objective bridge as a continuous ring. Both sections use nominal dimensions.", 10)
    fig.savefig(path, format="png")
