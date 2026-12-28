"""Audit the weighted emission and 450 mm gun exit of a live FEM replay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from temsim.cpu_resources import numerical_job
from temsim.fem.gun_beam import beam_metrics, distribution, kinetic_eV
from temsim.fem.normal_default import COUNT, SEED
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.ray_paths import representative_indices

if __package__:
    from .population_trace import prepare_population
else:
    from population_trace import prepare_population


def current_balance(events, weights, stops):
    """Charge a stopped ray only to its first contact, including tip recapture."""
    rows = []
    for event in np.unique(events):
        if event < -2 or event >= len(stops):
            raise ValueError("Unresolved trajectory or invalid material index")
        label = {-2: "tip_return", -1: "gun_exit"}.get(int(event))
        mask = events == event
        rows.append(dict(event=int(event), surface=label or stops[event]["key"],
                         count=int(mask.sum()), current_nA=float(weights[mask].sum()*1000)))
    if not np.isclose(sum(x["current_nA"] for x in rows), weights.sum()*1000, rtol=1e-12, atol=0.):
        raise ValueError("Incomplete first-contact current balance")
    return rows


def plot(output, metrics, exits, weights, reference_eV):
    from matplotlib.figure import Figure

    w = weights / weights.sum()
    xy = exits[:, :2]*1e6 - metrics["centroid_um"]
    slope = exits[:, 3:5]/exits[:, 5, None] - np.array(metrics["mean_slope_mrad"])*.001
    fig = Figure(figsize=(11.2, 7.65), dpi=165)
    left, right = "#006b72", "#973f10"
    fig.text(.074, .945, f'Normal   /   Gun exit at {metrics["z_mm"]:g} mm',
             weight="bold", fontsize=19, color="#1d3544")
    fig.text(.074, .902,
             f'{metrics["emitted"]:,} emitted     {metrics["survivors"]:,} survivors     '
             f'{metrics["exit_nA"]:.3f} nA     {100*metrics["transmission"]:.3f}% of emitted current',
             fontsize=12, color="#354858")
    axes = fig.subplots(2, 2).ravel()
    fig.subplots_adjust(left=.086, bottom=.094, right=.968, top=.814, hspace=.60, wspace=.26)
    for ax in axes:
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(color="#dde5ea", alpha=.8)
        ax.tick_params(labelsize=9)
    for ax, values, key, label, title in (
        (axes[0], np.linalg.norm(xy, axis=1), "radius_um", "Radius from centroid (µm)", "Radial containment"),
        (axes[1], np.arctan(np.linalg.norm(slope, axis=1))*1000., "divergence_mrad",
         "Polar angle (mrad)", "Angular containment")
    ):
        order = np.argsort(values)
        ax.step(values[order], np.cumsum(w[order])*100., where="post", lw=2, color=left)
        ax.set(xlabel=label, ylabel="Exit current (%)", xlim=(0., 1.06*max(values)), ylim=(0., 105.))
        ax.set_title(title, loc="left", weight="bold", fontsize=12)
        for n in (50, 95):
            value = metrics[key][f"p{n}"]
            ax.scatter(value, n, s=25, color=right, zorder=3)
            ax.annotate(f"{n}%   {value:.4g}", (value, n), xytext=(-8, 0), ha="right", va="center",
                        textcoords="offset points", fontsize=10, color=right)
    ax = axes[2]
    energy = kinetic_eV(exits[:, 3:6])-reference_eV
    edges = np.linspace(0. if energy.min() >= 0. else energy.min(), np.ceil(energy.max()), 31)
    ax.hist(energy, weights=100*w, bins=edges, color=left, rwidth=.94)
    ax.set(xlabel=f"Kinetic energy above {reference_eV/1000:g} keV (eV)", ylabel="Exit current per bin (%)")
    ax.set_title("Kinetic energy", loc="left", weight="bold", fontsize=12)
    ax.text(.94, .84, f'σ = {metrics["kinetic_eV"]["sigma"]:.4f} eV', transform=ax.transAxes, ha="right")
    ax = axes[3]
    ax.scatter(xy[:, 0], slope[:, 0]*1e3, s=.18+13.*w/w.max(), alpha=.5, c=left, edgecolors="none")
    ax.set(xlabel="Horizontal position (µm)", ylabel="Horizontal slope (mrad)")
    ax.set_title("Exit phase space", loc="left", weight="bold", fontsize=12)
    ax.text(.04, .82, f'ρ = {metrics["position_slope_correlation"][0]:.5f}', transform=ax.transAxes)
    fig.savefig(output / "gun.png")


def run(profile, output, cache=None):
    mesh, _, exits, ids, weights, parents = prepare_population(
        profile, angular=True, count=COUNT, seed=SEED, gun_cache=cache, record_gun=True, capture_display=True)
    gun = mesh["gun_trace"]
    request = load_profile(input_file(profile, "electrodes"))["request"]
    stops = load_profile(input_file(profile, "source_profile"))["gun_stops"]
    c1, = [s for s in stops if s["key"] == "C1_aperture"]
    metrics = beam_metrics(exits, weights, ids)
    selected = representative_indices(np.arange(len(ids)), 256)
    retrace = gun.paths(ids, exits, selected, np.ones_like(ids))
    replay_ids = retrace["gun_source_ids"]
    tip_weight = weights/weights.sum()
    tip = dict(geometry=request["cathode_geometry"], source_admission=request["source_admission"],
               extraction_v=request["extraction_v"], gun_lens_voltage_kv=request["gun_lens_voltage_kv"],
               high_tension_v=request["high_tension_v"], accelerator=request["accelerator_field_model"],
               radius_nm=distribution(np.linalg.norm(gun.phase[:, :2], axis=1)*1e9, tip_weight),
               kinetic_eV=distribution(kinetic_eV(gun.phase[:, 3:6]), tip_weight), C1_aperture=c1)
    data = dict(schema="fem-gun-diagnostics-v1", tip=tip, sampling=mesh["population"], exit=metrics,
                contacts=current_balance(gun.events, weights, stops),
                max_peak_balance_error_eV=float(exits[:, 7].max()),
                gun_crossing_median=mesh["gun_crossovers"]["intervals"]["tip_to_gun_exit"]["median_crossings"],
                source_phase_current_sha256=profile["source_phase_current_sha256"],
                electrode_request_sha256=profile["electrode_request_sha256"],
                assets_sha256={k: profile["assets"][k]["sha256"] for k in (
                    "source_profile", "original_source", "electrodes", "electric_fem", "gun_table")},
                retrace=dict(matched_states=len(selected), matched_losses=len(replay_ids)-len(selected),
                             source_ids=replay_ids.tolist(), step_scale=gun.step))
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "exit.npz"
    np.savez_compressed(archive, source_ids=ids, parent_ids=parents[ids], current_uA=weights[ids],
                        position_m=exits[:, :3], u=exits[:, 3:6], time_s=exits[:, 6])
    data["exit_archive_sha256"] = sha256(archive.read_bytes()).hexdigest()
    (output / "gun.json").write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")
    plot(output, metrics, exits, weights[ids], tip["high_tension_v"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--gun-cache", type=Path)
    with numerical_job(1):
        args = parser.parse_args()
        run(load_profile(default_fem_profile()), args.output, args.gun_cache)
