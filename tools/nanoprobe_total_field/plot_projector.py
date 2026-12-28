"""Compare camera diffraction and imaging from the same recorded specimen arrivals."""
from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from matplotlib.ticker import MaxNLocator

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.projector import trial_trace
from temsim.fem.projector_options import plot_suffix
from temsim.fem.ray_paths import incident_lens_markers, load_fem_ray_paths, load_illumination_paths
from temsim.fem.relay import reference

if __package__:
    from .projector_trace import illumination_directory
else:
    from projector_trace import illumination_directory


def _incident(profile, directory):
    if directory is None:
        return load_fem_ray_paths(profile), load_profile(input_file(profile, "result"))
    report, _ = trial_trace(directory, profile)
    return load_illumination_paths(directory, report), report


def _load(folder, mode, profile, incident, z_sample, tip_xy, *, require_landings=False):
    root = folder / (mode+"-camera")
    path = root / "paths.npz"
    record = load_profile(root / "projection.json")
    calibration = record["calibration"]
    if require_landings or "incident_landings_sha256" in record:
        if not incident.get("landings_sha256") or record.get("incident_landings_sha256") != incident["landings_sha256"]:
            raise ValueError(f"{mode} projection does not match the specimen arrivals")
    if (record["reference"] != reference(profile) or record["incident_sha256"] != incident["field_sha256"]
            or calibration["mode"] != mode or calibration["detector"] != "camera"
            or record["path_sha256"] != sha256(path.read_bytes()).hexdigest()):
        raise ValueError(f"{mode} projection does not match the recorded FEM trace")
    with np.load(path, allow_pickle=False) as archive:
        d = dict(archive)
    ids, hits = d["source_ids"], d["all_hit"]
    if (len(set(ids)) != len(ids) or set(ids) != tip_xy.keys()
            or not np.isclose(d["z_mm"][0], z_sample, atol=1.e-7, rtol=0.)
            or not np.allclose(d["xy_mm"][:, 0], [tip_xy[i] for i in ids], atol=1.e-9, rtol=1.e-5)
            or not np.isclose(d["z_mm"][-1], record["geometry"]["detector_z_mm"], atol=1.e-7, rtol=0.)
            or len(set(d["all_ids"])) != len(hits) or len(hits) != incident["sample"]
            or int(hits.sum()) != record["detector_rays"]
            or not np.isclose(d["current_uA"][hits].sum()*1.e6, record["detector_pA"], atol=1.e-9, rtol=1.e-8)):
        raise ValueError(f"Inconsistent emitter identities, specimen handoff or camera hits for {mode}")
    return record, d


def _limit(values):
    peak = max(float(np.nanmax(abs(a))) for a in values)
    scale = 10.**np.floor(np.log10(max(peak, 1.e-8)))
    return next(m*scale for m in (1., 1.5, 2., 3., 4., 5., 6., 8., 10., 12.) if m*scale >= 1.06*peak)


def _tip_to_camera(rays, projected):
    """Keep the receiver's row order, removing only the shared specimen plane."""
    by_id = {rays.source_ids[i]: i for i in np.flatnonzero(rays.groups == 3)}
    rows = [by_id[k] for k in projected["source_ids"]]
    z = np.concatenate((rays.z_mm[:-1], projected["z_mm"]))
    x = np.concatenate((rays.xy_mm[rows, :-1, 0], projected["xy_mm"][:, :, 0]), axis=1)
    if not np.isfinite(z).all() or not (np.diff(z) > 0.).all() or not np.isfinite(x[projected["hit"]]).all():
        raise ValueError("Discontinuous tip-to-camera trajectories")
    return z, x


INK, NOTE, GRID = "#112f46", "#466177", "#cbd8e0"
COLOURS = ("#2362ae", "#008277")


def _rays(ax, z, x, labels, limit, colour, units):
    ax.set_xlim(z[0], z[-1])
    ax.set_ylim(-limit, limit)
    ax.set_ylabel(f"X  ({units})", color=NOTE, fontsize=10)
    ax.set_facecolor("#f5f8fb")
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=NOTE, length=2.5, labelsize=9, pad=4)
    ax.xaxis.set_major_locator(MaxNLocator(10, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_locator(MaxNLocator(4))
    ax.axhline(0., lw=.8, color=GRID)
    for pos, label in labels:
        ax.axvline(pos, lw=1., ls="--", color="#91a9bd", zorder=1)
        align = "left" if pos <= z[0]+1 else "right" if pos >= z[-1]-1 or label == "Gun exit" else "center"
        ax.text(pos, 1.034, label, ha=align, transform=ax.get_xaxis_transform(), color=NOTE, fontsize=9)
    ax.plot(z, x.T, color=colour, alpha=.36, lw=.60, zorder=2)


def draw(folder, output, *, illumination=None, manifest=None, use_reference=False):
    manifest = manifest or default_fem_profile()
    profile = load_profile(manifest)
    if use_reference and illumination is not None:
        raise ValueError("Select a reference beam or an illumination directory")
    local = illumination is None and not use_reference and normal_default.is_reference_profile(manifest)
    if local:
        candidates = (illumination_directory(folder / (mode + "-camera")) for mode in ("imaging", "diffraction"))
        illumination = next((path for path in candidates if path.is_dir()), None)
        if illumination is None:
            raise ValueError("No illumination beside the camera projections. Supply their source with --illumination.")
    rays, report = _incident(profile, illumination)
    if abs(rays.z_mm[0]) > 1.e-9:
        raise ValueError("Missing gun trajectories. Retrace from the emitting tip before plotting.")
    use = rays.groups == 3
    ids, upstream = rays.source_ids[use], rays.xy_mm[use]
    tip_xy = dict(zip(ids, upstream[:, -1], strict=True))
    if not len(ids) or len(tip_xy) != len(ids):
        raise ValueError("Need unique specimen arrivals for this diagram")
    rows = [_load(folder, mode, profile, report, rays.z_mm[-1], tip_xy, require_landings=illumination is not None)
            for mode in ("diffraction", "imaging")]
    if set(rows[0][1]["all_ids"]) != set(rows[1][1]["all_ids"]):
        raise ValueError("The two camera settings must share one launch population")
    figure = Figure(figsize=(14, 9), facecolor="white")
    figure.text(.058, .946, "From emitting tip to camera", fontsize=23, weight="bold", color=INK)
    figure.text(.058, .906, f"Open beam   /   {rows[0][0]['calibration']['energy_ev']/1000:g} kV   /   "
                f"{len(ids)} matched trajectories   /   {report['sample']:,} specimen arrivals   /   "
                "No specimen scattering", color=NOTE, fontsize=12)
    figure.add_artist(plt_line(.058, .96, .883))
    left, width, height = .067, .701, .158
    top = figure.add_axes([left, .64, width, height])
    figure.text(left, .843, "Illumination detail", color=INK, weight="bold", fontsize=14)
    figure.text(left+width, .843, f"Specimen at {rays.z_mm[-1]:,.2f} mm", ha="right", color=NOTE, fontsize=11)
    labels = [(z, name) for z, name in incident_lens_markers(profile, report) if name != "Gun lens"]
    wide_labels = [(z, name) for z, name in labels if name in ("Tip", "Gun exit", "C1", "C2", "C3", "ADL")]
    x = upstream[:, :, 0]*1000.
    _rays(top, rays.z_mm, x, labels, _limit([x]), "#3b637c", "µm")
    figure.text(.81, .782, "Camera hits", color=INK, fontsize=14, weight="bold")
    figure.text(.81, .751, "Each dot marks one\ntransmitted ray. Current\nuses all hit weights.\n\nCentral crop · X and Y in mm",
                va="top", linespacing=1.38, fontsize=10, color=NOTE)
    limit = _limit([upstream[:, :, 0]] + [v for _, data in rows for v in
                    (data["xy_mm"][:, :, 0], data["final_mm"][data["all_hit"]]) if v.size])
    for (record, data), colour, y in zip(rows, COLOURS, (.37, .10), strict=True):
        mode = record["calibration"]["mode"]
        validation = record["validation"]
        scale = (f"{validation['b_norm_mm']:.2f} mm camera length" if mode == "diffraction"
                 else f"{validation['a_norm']:,.0f}× magnification")
        figure.text(left, y+.204, mode.capitalize(), color=colour, weight="bold", fontsize=14)
        figure.text(left+.123, y+.204, scale + plot_suffix(record), color=INK, fontsize=11)
        figure.text(left+width, y+.204,
                    f"{record['detector_rays']:,} / {record['specimen_rays']:,} hits    ·    "
                    f"{record['detector_pA']:.3f} pA", color=NOTE, ha="right", fontsize=11)
        ax = figure.add_axes([left, y, width, height])
        labels = [*wide_labels, (rays.z_mm[-1], "Specimen / OL"),
                  *((record["field"]["peak_z_mm"][key], key) for key in ("DL", "IL", "P1", "P2")),
                  (record["geometry"]["planes_mm"]["projection_chamber_dpa_aperture"], "DPA"),
                  (data["z_mm"][-1], "Camera")]
        z, x = _tip_to_camera(rays, data)
        _rays(ax, z, x, labels, limit, colour, "mm")
        camera = figure.add_axes([.815, y, .135, height])
        camera.set_aspect("equal")
        camera.set_facecolor("#f5f8fb")
        camera.set_xlim(-limit, limit)
        camera.set_ylim(-limit, limit)
        camera.spines[:].set_color(GRID)
        camera.set_xticks([-limit, 0., limit])
        camera.set_yticks([-limit, 0., limit])
        camera.tick_params(colors=NOTE, labelsize=8, length=2.)
        camera.axhline(0., color=GRID, lw=.7)
        camera.axvline(0., color=GRID, lw=.7)
        hits = data["final_mm"][data["all_hit"]]
        camera.scatter(*hits.T, color=colour, s=4., alpha=.55, edgecolors="none")
    figure.text(left, .031, "Z from emitting tip  (mm)", color=INK, fontsize=11, weight="bold")
    figure.text(.253, .031, "C1/C2 use split gaps when installed. DL, IL, P1 and P2 mark axial field peaks.",
                color=NOTE, fontsize=10)
    figure.savefig(output, dpi=155)


def plt_line(x0, x1, y):
    from matplotlib.lines import Line2D
    return Line2D([x0,x1], [y,y], lw=1, color=GRID)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, help="Contains diffraction-camera and imaging-camera")
    parser.add_argument("output", type=Path)
    beam = parser.add_mutually_exclusive_group()
    beam.add_argument("--illumination", type=Path, help="Use this illumination instead of the matching "
                      "imaging-camera-illumination or diffraction-camera-illumination directory")
    beam.add_argument("--reference", action="store_true",
                      help="Use the profile's archived arrivals instead of optimized Normal illumination")
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    args = parser.parse_args(argv)
    draw(args.folder, args.output, illumination=args.illumination, manifest=args.profile, use_reference=args.reference)


if __name__ == "__main__":
    main()
