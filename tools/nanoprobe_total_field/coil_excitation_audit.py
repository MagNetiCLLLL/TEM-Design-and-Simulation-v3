"""Compare the actual signed Ideal Coil section currents in four camera jobs.

Use one illumination setting with both imaging and diffraction for each design.
The absolute ampere-turn sum counts counter-wound groups separately. The RMS
weights each group by its physical turns. Neither estimates electrical power.
"""
import argparse
import json
from pathlib import Path

import numpy as np

from temsim import input_io
from temsim.coil_projector import MODES, OBJECTIVE, PROJECTORS
from temsim.editor_batch_gun import digest, restore_job
from tools.nanoprobe_total_field.coil_gradient_audit import KEYS, objective_pairs


LENSES = dict(zip(("OL", "DL", "IL", "P1", "P2"), (OBJECTIVE, *PROJECTORS), strict=True))
CASES = ("baseline", "active")
METRICS = ("peak_group_a", "turn_rms_a", "absolute_ampere_turns")


def excitation(turns, ampere_turns):
    """Recover signed currents from the field annuli in physical winding order."""
    n, ni = np.asarray(turns), np.asarray(ampere_turns, float)
    if (n.ndim != 1 or not len(n) or not np.issubdtype(n.dtype, np.integer)
            or ni.shape != n.shape or np.any(n <= 0) or not np.isfinite(ni).all()):
        raise ValueError("Expected positive integral turns and one finite excitation per group")
    current = ni/n
    return dict(group_currents_a=current.tolist(), peak_group_a=float(np.max(abs(current))),
                turn_rms_a=float(np.sqrt(np.average(current**2, weights=n))),
                absolute_ampere_turns=float(abs(ni).sum()), net_ampere_turns=float(ni.sum()))


def winding(owner):
    """Bind each electrical cell to one solver annulus at the same position."""
    definition = owner.provenance["winding_current_definition"]
    cells = owner.provenance["internal_current_distribution"]["cells"]
    if not cells or len(cells) != len(owner.coils) or any(c["uniform_interval_collapsed"] for c in cells):
        raise ValueError("Expected one annulus per separately driven group")
    cells = sorted(cells, key=lambda c: (c["start_z_mm"], c["inner_radius_m"]))
    partition = []
    ni = []
    for cell, coil in zip(cells, sorted(owner.coils, key=annulus_position), strict=True):
        bounds = [cell[k] for k in ("start_z_mm", "end_z_mm", "inner_radius_m", "outer_radius_m")]
        z, radius = annulus_position(coil)
        actual = [z, z+1000.*coil.length_m, radius, coil.outer_radius_m]
        if (not np.allclose(actual, bounds, atol=1.e-10, rtol=0.)
                or np.any(coil.registration.origin_array_m[:2])
                or not np.array_equal(coil.registration.rotation_array, np.eye(3))):
            raise ValueError("Annulus geometry differs from the centered electrical cell")
        turns = cell["turn_count"]
        if not np.allclose([cell["ampere_turns"], turns*cell["current_a"],
                            turns*cell["current_ratio"]*definition["current_a"]],
                           coil.ampere_turns, rtol=1.e-12, atol=1.e-10):
            raise ValueError("Physical annulus disagrees with the group excitation")
        ni.append(coil.ampere_turns)
        partition.append(dict(winding=cell["winding_key"], interval=cell["interval_index"],
                              turns=turns, z_mm=bounds[:2], radii_m=bounds[2:]))
    counts = [p["turns"] for p in partition]
    if sum(counts) != definition["total_turn_count"]:
        raise ValueError("Group turns disagree with physical winding")
    stats = excitation(counts, ni)
    stats["master_current_a"] = definition["current_a"]
    return partition, stats


def annulus_position(coil):
    origin = coil.registration.origin_array_m[2]
    return (1000.*(origin+coil.center_z_m-.5*coil.length_m), coil.inner_radius_m)


def capture(path, mode):
    from temsim.physics.copper_coil_field_provider import CopperCoilAssemblyPotential
    from temsim.physics.unified_field_runtime import get_unified_field_runtime

    request = json.loads(path.read_bytes())
    context = request["context"]
    if context["method"] != "coil" or context["mode"] != mode or request["step_mm"] != .05:
        raise ValueError(f"Expected a high-accuracy Ideal Coil {mode} request")
    state = restore_job(request)
    if (state.ac_deflector.scan_enabled or state.descan_deflector.scan_enabled
            or not state.camera.inserted or state.beam_voltage_kv != 300.):
        raise ValueError("Use stationary 300 kV camera settings")
    with input_io.input_scope(state, inherit=False):
        sources = get_unified_field_runtime(state).snapshot.contributions
        owners = {r.source_id: r.potential for r in sources if isinstance(r.potential, CopperCoilAssemblyPotential)}
        if set(owners) != set(KEYS):
            raise ValueError("Unexpected lens collection")
        objective_pairs(owners[OBJECTIVE], state.sample.z_mm)
        geometry = {k: obj.provenance["geometry_fingerprint"] for k, obj in owners.items()}
        partitions, measurements = {}, {}
        for name, key in LENSES.items():
            partitions[name], measurements[name] = winding(owners[key])
    return dict(illumination=context["illumination"], request_sha256=digest(path),
                geometry_sha256=geometry, groups=partitions, lenses=measurements)


def compare(captures):
    reference = captures["baseline"]["imaging"]
    report = {k: reference[k] for k in ("illumination", "geometry_sha256", "groups")}
    for case in CASES:
        report[case] = {}
        for mode in MODES:
            data = captures[case][mode]
            for key in ("illumination", "geometry_sha256", "groups"):
                if data[key] != reference[key]:
                    raise ValueError(f"Changed {key} in {case} {mode}")
            if data["lenses"]["OL"] != captures[case]["imaging"]["lenses"]["OL"]:
                raise ValueError("Objective excitation changed on projection switch")
            report[case][mode] = {k: data[k] for k in ("request_sha256", "lenses")}
    report["reduction_percent"] = {}
    for mode in MODES:
        rows = report["reduction_percent"][mode] = {}
        for lens in LENSES:
            old, new = (report[c][mode]["lenses"][lens] for c in CASES)
            rows[lens] = {k: 100.*(1.-new[k]/old[k]) if old[k] else None for k in METRICS}
    report["peak_per_group_across_modes_a"] = {
        c: {name: np.maximum.reduce([np.abs(report[c][mode]["lenses"][name]["group_currents_a"])
                                     for mode in MODES]).tolist() for name in LENSES}
        for c in CASES}
    report["increases"] = [{"mode": mode, "lens": lens, "metric": k}
                           for mode in MODES for lens in LENSES for k in METRICS
                           if report["active"][mode]["lenses"][lens][k] > report["baseline"][mode]["lenses"][lens][k]]
    return report


def plot(path, report):
    """Show both projections and retain numeric values for low-current DL."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Patch

    colors = ("#b35616", "#007a79")
    ink, grey = "#172f49", "#52677b"
    fig = Figure(figsize=(14, 8.5), dpi=150, facecolor="white")
    axes = fig.subplots(2, 3)
    fig.subplots_adjust(left=.075, right=.98, top=.785, bottom=.117, hspace=.50, wspace=.26)
    fig.text(.036, .929, "Winding excitation by lens", color=ink, weight="bold", fontsize=20)
    fig.text(.037, .885, "Each pair compares the same physical groups. The objective includes both winding packs.",
             color=grey, fontsize=11.5)
    fig.legend(handles=[Patch(color=c, label=label) for c, label in zip(colors, ("Previous", "Current"))],
               loc="upper right", bbox_to_anchor=(.98, .963), frameon=False, ncol=2, fontsize=11.)
    for col, (metric, title) in enumerate(zip(METRICS, ("Peak group current (A)", "Turn-weighted RMS (A)",
                                                      "Absolute ampere-turns (kA·turn)"), strict=True)):
        values = np.array([[[report[c][mode]["lenses"][lens][metric] for lens in LENSES]
                            for c in CASES] for mode in MODES])
        if metric == "absolute_ampere_turns":
            values *= .001
        for i, mode in enumerate(MODES):
            ax = axes[i, col]
            if not col:
                ax.text(-.125, 1.12, mode.capitalize(), color=ink, weight="bold",
                        fontsize=13.5, transform=ax.transAxes)
            ax.set_title(title, color=ink, fontsize=11., loc="left", pad=7)
            for row, color, offset in zip(values[i], colors, (-.195, .195), strict=True):
                bars = ax.barh(np.arange(len(row))+offset, row, color=color, height=.337)
                ax.bar_label(bars, labels=[f"{v:,.1f}" for v in row], padding=4, color=ink, fontsize=9.)
            ax.set_yticks(range(len(LENSES)), LENSES)
            ax.invert_yaxis()
            ax.set_xlim(0., max(1., values.max()*1.30))
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#dbe4ed", lw=.7)
            ax.spines[:].set_visible(False)
            ax.tick_params(axis="both", length=0., colors=grey)
    fig.text(.037, .035, "Each column shares a scale. Opposite polarities add in the absolute total. "
             "RMS describes winding current distribution.", color=grey, fontsize=10.5)
    fig.savefig(path)


def main():
    from temsim.fem import eels_mesh, illumination_mesh, projector_mesh
    from temsim.fem.profiles import default_fem_profile, load_profile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    for prefix in ("", "baseline-"):
        for mode in MODES:
            parser.add_argument("--"+prefix+mode, type=Path, required=True)
    parser.add_argument("--plot", type=Path)
    args = parser.parse_args()
    eels_mesh.load()
    projector_mesh.load()
    mesh = dict(eels=eels_mesh.MESH_SHA256, projector=projector_mesh.MESH_SHA256,
                column=illumination_mesh.verify_inputs(load_profile(default_fem_profile())))
    jobs = {case: {mode: capture(getattr(args, prefix+mode), mode) for mode in MODES}
            for case, prefix in (("baseline", "baseline_"), ("active", ""))}
    report = compare(jobs)
    report["installed_mesh"] = mesh
    if args.plot:
        plot(args.plot, report)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    for mode in MODES:
        peak = {name: round(v["peak_group_a"], 3) for name, v in report["active"][mode]["lenses"].items()}
        print(mode, "peak current in A", peak)
    print("Increases across all three metrics", len(report["increases"]))


if __name__ == "__main__":
    main()
