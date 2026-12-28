"""Plot occupied Si channels through the calibrated projector and count arrivals by radius."""
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure
from temsim.fem.projector_options import plot_suffix


def plot_hits(directory, meta, tracer):
    """Reintegrate representative occupied rings. Use all integer arrivals for the histogram."""
    directory = Path(directory)
    field = meta["projection"]["field"]
    geometry = tracer.geometry
    fig = Figure(figsize=(10, 5), layout="constrained")
    left, right = fig.subplots(1, 2, gridspec_kw={"width_ratios": (2.15, 1.)})
    colors = ("#08796c", "#51789a", "#cc7728")
    totals = meta["counts"]
    names = ("detected", "missed", "blocked")
    bins = np.linspace(0., geometry.outer_mm, 89)
    histogram = np.zeros((2, len(bins)-1), dtype=np.int64)
    shown = set()
    for index, mode in enumerate(meta["modes"], 1):
        with np.load(directory/"channels"/f"mode-{index}.npz", allow_pickle=False) as data:
            counts = data["electrons"].sum(axis=(0,1))
            angles, hits, stops = data["canonical_mrad"], data["hit"], data["stop_index"]
            radius = data["radius_mm"]
        for kind, mask in enumerate((hits, ~hits & (stops == -1), stops >= 0)):
            if kind < 2:
                histogram[kind] += np.histogram(radius[mask], bins, weights=counts[mask])[0]
            indices = np.flatnonzero(mask & (counts > 0))
            if not len(indices):
                continue
            pick = indices[np.linspace(0, len(indices)-1, min(8,len(indices)), dtype=int)]
            states = np.zeros((len(pick),4))
            states[:,2] = angles[pick]*.001
            result = tracer.trace(states, mode["energy_eV"], canonical=True, keep=len(pick))
            if (not np.array_equal(result.hit, hits[pick])
                    or not np.array_equal(result.stop_index, stops[pick])
                    or not np.allclose(np.linalg.norm(result.final_mm,axis=1), radius[pick],
                                       atol=1.e-8, rtol=1.e-8, equal_nan=True)):
                raise ValueError("The plotted trajectories differ from the counted Si channels")
            lines = left.plot(result.z_mm, np.linalg.norm(result.xy_mm,axis=2).T,
                              lw=.85, color=colors[kind], alpha=.62)
            if kind not in shown:
                lines[0].set_label(f"{names[kind].capitalize()}   {totals[names[kind]]:,}")
                shown.add(kind)
    if histogram[0].sum() != totals["detected"] or histogram[1].sum() != totals["missed"]:
        raise ValueError("Radius bins do not account for the entire transmitted population")
    for key in ("OL", "DL", "IL", "P1", "P2"):
        z = field["peak_z_mm"][key]
        left.axvline(z, lw=.7, color="#bdc8d4", zorder=0)
        left.text(z, 1.01, "Si / OL" if key=="OL" else key, transform=left.get_xaxis_transform(),
                  ha="left" if key=="OL" else "center", fontsize=9)
    dpa = geometry.planes_mm["projection_chamber_dpa_aperture"]
    left.axvline(dpa, lw=.9, color="#aa7734", ls="--")
    left.text(dpa, 1.01, "DPA", ha="right", fontsize=9, transform=left.get_xaxis_transform())
    left.set(xlim=(geometry.sample_z_mm,geometry.detector_z_mm), xlabel="Z from tip (mm)",
             ylabel="Radius (mm)", ylim=(0,None))
    left.grid(axis="y", alpha=.18)
    if shown:
        left.legend(loc="upper left", fontsize=9, framealpha=.94)
    right.axvspan(geometry.inner_mm, geometry.outer_mm, color=colors[0], alpha=.08)
    right.axvline(geometry.inner_mm, lw=.9, ls="--", color=colors[0])
    for i, counts in enumerate(histogram):
        valid = counts > 0
        right.bar(bins[:-1][valid], counts[valid], width=np.diff(bins)[valid],
                  align="edge", color=colors[i], lw=0)
    if histogram.any():
        right.set_yscale("log")
        right.set_ylim(bottom=.7)
    right.set(xlim=(0.,geometry.outer_mm), xlabel="Landing radius (mm)", ylabel="Electrons per radial bin",
              title="HAADF plane")
    right.grid(axis="y", alpha=.18)
    length = meta["projection"]["calibration"]["camera_length_mm"]
    fig.suptitle(f"Si [110]    /    {length:.4g} mm diffraction    /    {totals['detected']:,} HAADF hits"
                 f"{plot_suffix(meta['projection'])}\n"
                 "Selected occupied trajectories at left    ·    All transmitted electrons at right", fontsize=12)
    fig.savefig(directory/"haadf_paths.png", dpi=155)
