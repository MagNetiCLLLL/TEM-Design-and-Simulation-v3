"""Weighted, uncensored accounting and full-column plots for a matched FEM trace."""

from common import OUT, read, sha
from temsim.fem.front_focal_plane import native_front_focal_plane
from temsim.fem.probe_screen import screen, validate_targets
from temsim.fem.profiles import (
    FEM_ILLUMINATION_LABELS, fem_beam_condition, fem_illumination_mode,
)
from temsim.physics.post_c2_acceptance import assess_post_c2
import csv
import sys

import numpy as np


def _plotter():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def profile(paths, weights, z):
    rows = []
    for k, pos in enumerate(z):
        xy = paths[:, k, :] * 1e6
        valid = np.isfinite(xy).all(axis=1)
        w = weights[valid]
        if not w.size:
            rows.append([pos * 1000, 0, 0, *[np.nan] * 6])
            continue
        points = xy[valid].astype(float)
        centre = np.average(points, axis=0, weights=w)
        neff = w.sum() ** 2 / (w @ w)
        se = np.sqrt(((w[:, None] * (points - centre)) ** 2).sum(axis=0)) / w.sum()
        rows.append(
            [pos * 1000, w.size, w.sum(), *centre, np.linalg.norm(centre), *se, neff]
        )
    return np.array(rows)


def pick(indices, n):
    if not len(indices):
        return indices
    return indices[np.linspace(0, len(indices) - 1, min(n, len(indices)), dtype=int)]


def accelerator_profile(destination, request, electric_field):
    """Plot the declared cross section alongside the solved on-axis potential."""
    from temsim.gun_accelerator_geometry import GunAnnulus
    annuli = tuple(GunAnnulus(**row) for row in request.get("accelerator_stack", ()))
    if not annuli:
        return
    plt = _plotter()
    from matplotlib.patches import Rectangle
    from matplotlib.ticker import MultipleLocator

    roles = {
        "voltage_ring": ("#69798a", "Grading electrodes"),
        "dielectric": ("#dcc7aa", "Ceramic"),
        "floating_tube": ("#286560", "Floating Ni–Fe sleeve"),
        "divider_tube": ("#286560", "Ni–Fe sleeve segments on the divider"),
        "exit_anode": ("#b17d43", "Independent anode"),
    }
    fig, (section, axis) = plt.subplots(2, 1, sharex=True, figsize=(9.6, 6.0), layout="constrained")
    seen = set()
    for body in annuli:
        color, label = roles[body.role]
        section.add_patch(Rectangle(
            (body.start_mm, body.inner_radius_mm), body.stop_mm - body.start_mm,
            body.outer_radius_mm - body.inner_radius_mm, color=color,
            label=label if body.role not in seen else None,
        ))
        seen.add(body.role)
    section.set(ylim=(0, max(row.outer_radius_mm for row in annuli) * 1.08),
                ylabel="Radius (mm)", title="Accelerator half-section · nominal internal dimensions")
    section.legend(ncol=4, loc="center", bbox_to_anchor=(0.5, 0.205),
                   fontsize=8.5, frameon=False)
    z_mm = np.asarray(electric_field["z"]) * 1000
    on_axis_kv = np.asarray(electric_field["voltage"])[0] * 0.001
    axis.plot(z_mm, on_axis_kv, color="#175d78", lw=2.1, label="FEM potential on beam axis")
    divider = [w for w in annuli if w.role == "voltage_ring"]
    v0 = next(w.potential_rise_v for w in annuli if w.role == "exit_anode")
    axis.scatter([(w.start_mm + w.stop_mm)/2 for w in divider],
                 [(v0 + w.divider_fraction*(request["high_tension_v"] - v0)) * 0.001 for w in divider],
                 color="#ad5730", s=30, zorder=3, label="Applied outer-ring voltages")
    axis.set(xlim=(-2, request["domain"]["gun_exit_m"] * 1000),
             ylabel="Potential above tip (kV)", xlabel="Distance from emitting tip (mm)")
    axis.xaxis.set_major_locator(MultipleLocator(50))
    axis.legend(loc="upper left", fontsize=9)
    axis.grid(alpha=0.18)
    fig.savefig(destination / "accelerator-section-potential.png", dpi=150)
    plt.close(fig)


def departures(rows):
    out = {}
    for threshold in (1.0, 5.0, 10.0, 25.0, 50.0, 100.0):
        distance = rows[:, 5] > threshold
        onset = None
        for i in np.flatnonzero(distance):
            j = np.searchsorted(rows[:, 0], rows[i, 0] + 2.0)
            if j < len(rows) and distance[i : j + 1].all():
                onset = float(rows[i, 0])
                break
        out[str(threshold)] = onset
    return out


def column_crossovers(mode, z_mm, paths_m, weights, **planes):
    """Score the same weighted particle history against the selected optical planes."""
    from temsim.optics.relative_crossovers import (
        fem_microprobe_regions, fem_relative_crossover_report, sampled_relative_crossover_report,
    )
    if mode == "micro_probe":
        try:
            regions = fem_microprobe_regions(**planes)
        except (KeyError, ValueError, TypeError, IndexError) as exc:
            return dict(status="UNRESOLVED", message=str(exc), intervals={})
        return sampled_relative_crossover_report(z_mm, paths_m, weights, regions=regions)
    return fem_relative_crossover_report(
        z_mm, paths_m, weights, large_angle=mode == "nano_probe_large_angle", **planes)


def summarize(name, destination=OUT, base=OUT, *, population=None, targets=None, plots=True):
    excitation = base / "excitation.json"
    if not excitation.is_file() and base == OUT:
        from common import excitation_file
        excitation = excitation_file()
    settings = read(excitation) if excitation.is_file() else {}
    mode = fem_illumination_mode(settings)
    condition = fem_beam_condition(settings)
    targets = validate_targets(condition, settings.get("targets") if targets is None else targets)
    # NPZ members are decompressed on every lookup. Reuse the large path
    # arrays for the plots, the crossover analysis and the display sample.
    with np.load(destination / (name + "-trace.npz")) as trace, np.load(
        destination / (name + "-tip.npz")
    ) as gun:
        # Local fields and gun stations are read by launch ID on demand.
        d = {key: trace[key] for key in trace.files if key != "plane_B_T"}
        tip = {key: gun[key] for key in gun.files if key != "gun_station_states"}
    source_metadata = {}
    if "source_sampling" in tip or "source_sampling" in d:
        from trial import source

        if not {"source_sampling", "source_sha"}.issubset(tip) or not {
            "source_sampling", "source_sha"
        }.issubset(d):
            raise ValueError("Missing emission identity for a paired trace")
        source_profile, paired = source(base, paired=True, population=population)
        for result in (tip, d):
            if (str(result["source_sampling"]) != source_profile["source_sampling"]
                    or str(result["source_sha"]) != source_profile["source_phase_current_sha256"]):
                raise ValueError("The gun, column and paired source do not match")
        np.testing.assert_array_equal(d["weights"], paired["weight_uA"])
        source_metadata = {
            "source_sampling": source_profile["source_sampling"],
            "source_phase_current_sha256": source_profile["source_phase_current_sha256"],
            "seed_archive_sha256": source_profile["source_file_sha256"],
        }
        if "population" in source_profile:
            source_metadata.update(population=source_profile["population"],
                                   seed_source_sha256=source_profile["seed_source_sha256"])
    ids = d["ids"]
    loss = d["loss"]
    z = d["z"]
    grid = d["grid"]
    paths = d["xy"]
    source_weights_uA = d["weights"]
    weight = source_weights_uA * 1000
    ev = tip["events"]
    gun = tip["ends"]
    gw = read(base / "tip-source.json")
    keep = (loss == -1) | (loss > int(d["last_foil"]))
    start = grid[int(d["last_foil"]) + 1]
    gun_exit_m = float(tip["z"][-1])
    # Count physical primary currents outside a reporting radius on any recorded plane.
    off_axis = assess_post_c2(dict(ids=ids, loss=loss, z=z, grid=grid, xy=paths,
                                   last_foil=d["last_foil"], weights=source_weights_uA,
                                   sample_z_m=d["sample_z_m"] if "sample_z_m" in d else grid[-1]),
                              radius_um=200.0)
    column_shift_m = gun_exit_m - 0.450
    section = (z >= start) & (z < 1.145 + column_shift_m)
    rows = profile(paths[np.ix_(keep, section)], weight[ids[keep]], z[section])
    header = "z_mm,live_particles,current_nA,centroid_x_um,centroid_y_um,displacement_um,dispersion_scale_x_um,dispersion_scale_y_um,effective_count"
    np.savetxt(
        destination / (name + "-centroid.csv"),
        rows,
        header=header,
        comments="",
        delimiter=",",
    )
    hits = []

    def add(key, indices, lo, hi):
        if len(indices):
            hits.append(
                dict(
                    part=key,
                    n=int(len(indices)),
                    nA=float(weight[indices].sum()),
                    first_mm=float(np.min(lo) * 1e3),
                    last_mm=float(np.max(hi) * 1e3),
                )
            )

    for event in np.unique(ev):
        if event == -1:
            continue
        idx = np.where(ev == event)[0]
        key = "tip return" if event == -2 else gw["gun_stops"][event]["key"]
        add(key, idx, gun[idx, 2], gun[idx, 2])
    hit = loss >= 0
    keys = d["keys"]
    owner = d["owner"]
    for part in np.unique(keys[owner[loss[hit]]]):
        take = hit.copy()
        take[hit] = keys[owner[loss[hit]]] == part
        add(part, ids[take], grid[loss[take]], grid[loss[take] + 1])
    hits.sort(key=lambda row: row["first_mm"])
    if plots:
        plt = _plotter()
        names = list(dict.fromkeys(row["part"] for row in hits))
        fig, ax = plt.subplots(
            figsize=(11, max(3.5, len(names) * 0.29 + 1.5)), layout="constrained"
        )
        for i, part in enumerate(names):
            entries = [h for h in hits if h["part"] == part]
            for row in entries:
                ax.plot([row["first_mm"], row["last_mm"]], [i, i], lw=3, color="#9f5630")
                ax.scatter([row["first_mm"]], [i], s=18, color="#9f5630")
            last = max(h["last_mm"] for h in entries)
            ax.annotate(
                f"{sum(h['n'] for h in entries):,}  ·  {sum(h['nA'] for h in entries):.4g} nA",
                (last, i),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
            )
        ax.set_yticks(np.arange(len(names)), [part.replace("_", " ") for part in names])
        ax.invert_yaxis()
        ax.set_xlim(-10, max((h["last_mm"] for h in hits), default=800) * 1.22 + 10)
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlabel("First physical intercept, distance from tip (mm)")
        ax.set_title(
            "Interception locations  |  Original primaries and absolute intercepted current"
        )
        fig.savefig(destination / (name + "-loss-map.png"), dpi=150)
        plt.close(fig)
    with (destination / (name + "-intercepts.csv")).open(
        "w", newline="", encoding="utf-8"
    ) as f:
        writer = csv.DictWriter(
            f, fieldnames=["part", "n", "nA", "first_mm", "last_mm"]
        )
        writer.writeheader()
        writer.writerows(hits)
    on = loss == -1
    w = weight[ids[on]]
    land = d["end"][on, :2] * 1e6
    # A source pair can contribute to multiple angular strata. Sampling
    # statistics must group those repeats by their original emitter ID.
    parent_ids = (paired["parent_ids"][ids[on]] if "population" in source_metadata
                  else ids[on] // 2)
    np.savez_compressed(
        destination / (name + "-landings.npz"),
        illumination_mode=mode,
        beam_condition=condition,
        source_ids=ids[on],
        parent_ids=parent_ids,
        current_nA=w,
        xy_um=land,
        slopes_dx_dz_dy_dz=d["end"][on, 2:],
        specimen_z_mm=float(z[-1] * 1000),
    )
    if sum(row["n"] for row in hits) + len(w) != len(ev) or not np.isclose(
        sum(row["nA"] for row in hits) + w.sum(), weight.sum(), atol=1e-8, rtol=1e-12
    ):
        raise ValueError("Incomplete physical current ledger")
    centre = None
    d95 = None
    electrode_request = read(base / "electrostatic.json")["request"]
    if source_metadata:
        from temsim.physics.fem_source_sampling import landing_metrics
        axial = None
        field_path = base / (name + "-column.npz")
        if field_path.is_file():
            from temsim.fem.front_focal_plane import specimen_field_T

            receipt = read(base / (name + "-bore.json"))
            if sha(field_path) != receipt["column_table_sha256"]:
                raise ValueError("Specimen magnetic table changed after tracing")
            with np.load(field_path) as column:
                if str(column["field_sha"]) != str(d["field_sha"]):
                    raise ValueError("Specimen field does not match the trace")
                axial = specimen_field_T(column, z[-1])
        probe = landing_metrics(d["end"][on], source_weights_uA[ids[on]], parent_ids,
                                axial_field_T=axial, energy_eV=electrode_request.get("high_tension_v"))
    if len(w):
        centre = np.average(land, axis=0, weights=w)
        if source_metadata:
            # The plot, legacy D95_um and geometric probe must use the same rays and boundary.
            d95 = probe["d95_nm"] / 1000
        else:
            from temsim.physics.beam_statistics import _weighted_quantile
            d95 = 2 * _weighted_quantile(np.linalg.norm(land - centre, axis=1), w, .95)
        centre = centre.tolist()
    if plots:
        fig, ax = plt.subplots(figsize=(5.5, 5.1), layout="constrained")
        ax.set(
            xlabel="Specimen x (µm)",
            ylabel="Specimen y (µm)",
            title=f"Specimen upper surface  |  {len(w):,} landings",
        )
        ax.set_aspect("equal")
        if len(w):
            dots = ax.scatter(land[:, 0], land[:, 1], c=w, cmap="viridis", s=21)
            ax.add_patch(
                plt.Circle(
                    centre, d95 / 2, fill=False, ls="--", color="#303030", label="D95"
                )
            )
            ax.scatter(*centre, marker="+", s=42, color="black", label="Current centroid")
            ax.autoscale_view()
            ax.legend(fontsize=8)
            fig.colorbar(dots, ax=ax, label="Represented current (nA per primary)")
        else:
            ax.text(
                0.5,
                0.5,
                "All primaries intercepted upstream",
                ha="center",
                transform=ax.transAxes,
            )
        fig.savefig(destination / (name + "-specimen.png"), dpi=155)
        plt.close(fig)
    actual = {}
    for label, target in [
        ("C2_exit", start),
        ("C3_winding_entrance", 0.8385 + column_shift_m),
        ("C3_mid", 0.915 + column_shift_m),
        ("ADL_mid", 1.0882 + column_shift_m),
        ("HP2_mid", 1.14454 + column_shift_m),
    ]:
        row = rows[np.argmin(abs(rows[:, 0] - target * 1e3))]
        actual[label] = [None if not np.isfinite(v) else float(v) for v in row]
    from trial import foil_intervals
    c2, = (row for row in electrode_request["rings"] if row["key"] == "condenser_aperture_2")
    foil = foil_intervals(grid, c2)
    if int(foil[-1]) != int(d["last_foil"]):
        raise ValueError("The trace and solved electrode use different C2 aperture exit planes.")
    entrance = grid[foil[0]]
    k = int(np.argmin(abs(z - entrance)))
    incoming = profile(paths[:, k : k + 1], weight[ids], z[k : k + 1])[0]
    incoming = [None if not np.isfinite(v) else float(v) for v in incoming]
    i0 = int(np.argmin(abs(z - start)))
    i1 = i0 + 1
    both = keep & np.isfinite(paths[:, i0, 0]) & np.isfinite(paths[:, i1, 0])
    exit_direction = None
    if both.any():
        # Finite interval estimate on the same IDs, so aperture selection cannot
        # introduce a spurious derivative at its exit.
        slopes = (paths[both, i1].astype(float) - paths[both, i0]) / (z[i1] - z[i0])
        exit_direction = dict(
            interval_mm=[float(z[i0] * 1000), float(z[i1] * 1000)],
            mean_tx_ty_mrad=(
                np.average(slopes, axis=0, weights=weight[ids[both]]) * 1000
            ).tolist(),
        )
    finite = rows[:, 1] > 0
    if plots:
        graphic(name, tip, d, keep, rows, hits, destination, c2["inner_m"] * 2e6, mode, condition)
    with np.load(base / "electrostatic.npz") as field:
        if not np.isclose(gun_exit_m, electrode_request["domain"]["gun_exit_m"], rtol=0, atol=1e-12):
            raise ValueError("The gun trace does not end at the solved electrode handoff")
        if plots and electrode_request.get("accelerator_stack"):
            accelerator_profile(destination, electrode_request, field)
    # Use the final relativistic momenta of actual gun survivors at the handoff.
    # The requested cathode-to-column voltage alone cannot verify acceleration.
    from temsim.physics.fei_tip_transport import REST_EV
    exit_energy = None
    if len(ids):
        u2 = np.einsum("ij,ij->i", gun[ids, 3:6], gun[ids, 3:6])
        kinetic_ev = REST_EV * u2 / (np.sqrt(1.0 + u2) + 1.0)
        exit_energy = dict(min_eV=float(kinetic_ev.min()),
                           current_weighted_mean_eV=float(np.average(kinetic_ev, weights=weight[ids])),
                           max_eV=float(kinetic_ev.max()),
                           max_energy_balance_error_eV=float(gun[ids, 7].max()))
    data = dict(
        **source_metadata,
        schema="temsim-fem-trace-v1",
        solution=name,
        illumination_mode=mode,
        beam_condition=condition,
        crossover_role="diagnostic_only",
        field_sha256=str(d["field_sha"]),
        electrode_request_sha256=str(d["electric_sha"]),
        emitted=len(ev),
        emitted_nA=float(weight.sum()),
        gun_exit=len(ids),
        gun_exit_z_mm=gun_exit_m * 1000,
        gun_exit_nA=float(weight[ids].sum()),
        gun_exit_kinetic_energy=exit_energy,
        C2_transmitted=int(keep.sum()),
        C2_transmitted_nA=float(weight[ids[keep]].sum()),
        sample=len(w),
        sample_nA=float(w.sum()),
        sample_z_mm=float(z[-1] * 1000),
        sample_centroid_um=centre,
        D95_um=d95,
        planes=actual,
        C2_incident=incoming,
        C2_exit_direction=exit_direction,
        post_c2_excursions=off_axis,
        plane_columns=header.split(","),
        last_occupied_observation_mm=(
            float(rows[finite, 0][-1]) if finite.any() else None
        ),
        sustained_displacement_threshold_um_to_z_mm=departures(rows),
        persistence_mm=2.0,
        intercepts=hits,
        max_column_step_um=float(np.diff(grid).max() * 1e6),
    )
    from temsim.optics.relative_crossovers import gun_crossover_report
    data["gun_crossovers"] = gun_crossover_report(
        tip["z"] * 1000, tip["paths"], weight * (tip["events"] == -1), gun_exit_mm=gun_exit_m * 1000)
    data["relative_crossovers"] = column_crossovers(
        mode, z * 1000, paths, weight[ids], geometry=read(base / "magnetic-input.json"),
        gun_exit_mm=gun_exit_m * 1000, surface_mm=data["sample_z_mm"],
        c2_aperture_mm=500.0 * (c2["start_m"] + c2["stop_m"]))
    for key in ("gun_crossovers", "relative_crossovers"):
        data[key]["role"] = "diagnostic_only"
    import json

    if source_metadata:
        from temsim.fem.ray_paths import write_fem_ray_paths
        # A report may be regenerated from an older column trace. Preserve
        # its own numerical identity rather than stamping it with today's code.
        data["column_interpolation"] = str(d.get("column_interpolation", "unversioned"))
        data["geometric_probe"] = probe
        ray_path = destination / (name + "-ray-paths.npz")
        write_fem_ray_paths(ray_path, tip, d)
        data["ray_paths_sha256"] = sha(ray_path)
    data["front_focal_plane"] = native_front_focal_plane(base, name, d, source_weights_uA)
    data["targets"] = targets
    data["acceptance"] = screen(data, mode, beam_condition=condition, targets=data["targets"])
    (destination / (name + "-result.json")).write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return data


def graphic(name, tip, d, keep, rows, hits, destination, c2_diameter_um, mode, condition):
    paths = d["xy"]
    ids = d["ids"]
    loss = d["loss"]
    events = tip["events"]
    gz = tip["z"] * 1000
    z = d["z"] * 1000
    column_shift_mm = float(gz[-1]) - 450.0
    plt = _plotter()
    fig, axs = plt.subplots(2, 1, figsize=(14, 7.6), sharex=True, layout="constrained")
    groups = [
        (pick(np.where(events != -1)[0], 36), "#999999", 0.27),
        (ids[pick(np.where(~keep)[0], 52)], "#c9653e", 0.42),
        (ids[pick(np.where(keep & (loss >= 0))[0], 76)], "#167683", 0.59),
        (ids[pick(np.where(loss == -1)[0], 48)], "#265bad", 0.65),
    ]
    selected = np.unique(np.concatenate([x[0] for x in groups]))
    gun_trace = tip["paths"][selected] * 1000
    for dim, ax in enumerate(axs):
        for group, color, alpha in groups:
            if len(group) == 0:
                continue
            ax.plot(
                gz,
                gun_trace[np.searchsorted(selected, group), :, dim].T,
                color=color,
                alpha=alpha,
                lw=0.65,
            )
            in_col = group[events[group] == -1]
            if len(in_col):
                ax.plot(
                    z,
                    paths[np.searchsorted(ids, in_col), :, dim].T * 1000,
                    color=color,
                    alpha=alpha,
                    lw=0.72,
                )
        for i, (pos, label) in enumerate(
            [
                (24, "Gun foil"),
                (445 + column_shift_mm, "C1 foil"),
                (500 + column_shift_mm, "C1"),
                (650 + column_shift_mm, "C2"),
                (765 + column_shift_mm, "C2 foil"),
                (915 + column_shift_mm, "C3"),
                (1088.2 + column_shift_mm, "ADL"),
                (1144.5 + column_shift_mm, "HP2"),
                (1300.85 + column_shift_mm, "HP1"),
                (1366.3 + column_shift_mm, "TL12"),
                (1522.5 + column_shift_mm, "Mini"),
                (z[-1], "Specimen"),
            ]
        ):
            ax.axvline(pos, lw=0.55, ls=":", color="#606971", alpha=0.8)
            if dim == 0:
                ax.text(
                    pos,
                    0.98 if i not in (2, 7, 9, 11) else 0.89,
                    label,
                    ha="center",
                    va="top",
                    fontsize=8,
                    transform=ax.get_xaxis_transform(),
                    bbox=dict(fc="white", alpha=0.8, ec="none", pad=0.2),
                )
        if dim == 1:
            for pos, label, level in [
                (1166.35, "TL22", 0.96),
                (1249.95, "TL21", 0.96),
                (1387.5, "Upper scan", 0.96),
                (1412.5, "Lower scan", 0.87),
                (1565.5, "Upper objective pole", 0.96),
            ]:
                pos += column_shift_mm
                ax.axvline(pos, color="#9198a0", lw=0.5, ls=":")
                ax.text(
                    pos,
                    level,
                    label,
                    transform=ax.get_xaxis_transform(),
                    ha="center",
                    va="top",
                    fontsize=8,
                )
        ax.axhline(0, color="#555555", lw=0.45)
        ax.set_ylabel(("x" if dim == 0 else "y") + " (mm)")
        ax.set_xlim(-12, z[-1] + 15)
        ax.grid(axis="y", alpha=0.15)
    axs[-1].set_xlabel("Axial distance from emitting tip (mm)")
    fig.suptitle(
        f"{FEM_ILLUMINATION_LABELS[mode]}  |  Requested {condition} beam  |  "
        "Tip to specimen upper surface\n"
        f"{len(events):,} traced  ·  representative rays shown  ·  {c2_diameter_um:g} µm C2 aperture",
        fontsize=15,
    )
    from matplotlib.lines import Line2D

    labels = [
        "Intercepted in gun",
        "Intercepted by or before C2 foil",
        "Transmitted through C2, then intercepted",
        "Reached specimen",
    ]
    axs[-1].legend(
        [Line2D([0], [0], color=color) for g, color, _ in groups if len(g)],
        [label for label, (g, _, _) in zip(labels, groups) if len(g)],
        loc="lower left",
        ncol=2,
        fontsize=8,
    )
    fig.savefig(destination / (name + "-full-column.png"), dpi=155)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10, 4.6), layout="constrained")
    for col, label, color in [
        (3, "x", "#266395"),
        (4, "y", "#c26737"),
        (5, "Radial displacement", "#242629"),
    ]:
        ax.plot(rows[:, 0], rows[:, col], label=label, color=color, lw=1.5)
    ax.axhline(0, lw=0.5, color="black")
    ax.set(
        xlabel="Axial distance from tip (mm)",
        ylabel="Current-weighted centroid (µm)",
        title="C2 aperture exit to HP2  |  Live transmitted primaries",
    )
    for pos, lab in [(765.1, "C2 foil"), (1088, "ADL"), (1144.54, "HP2")]:
        pos += column_shift_mm
        ax.axvline(pos, ls=":", lw=0.8, color="#5a6570")
        ax.text(
            pos, 0.02, lab, transform=ax.get_xaxis_transform(), ha="center", fontsize=8
        )
    ax.legend()
    ax.grid(alpha=0.18)
    fig.savefig(destination / (name + "-centroid.png"), dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    summarize(sys.argv[1])
