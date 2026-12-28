"""Compare the installed and a larger Mini winding with fresh FEM Microprobe rays."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from temsim.fem.illumination import Condenser, compose_field, effective_source_mm, set_lenses
from temsim.fem.mini_nonlinear import MiniObjective, calibrate_tl12
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker
from temsim.fem.split_condenser import SplitCondenser
from temsim.fem.window_study import WindowStudy
if __package__:
    from .population_trace import _column, evaluate_population, prepare_population
else:
    from population_trace import _column, evaluate_population, prepare_population


def _save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf-8")


def _trace(profile, mesh, table, rays, dense, destination):
    _, entering, weights, parents = rays
    audit = {}

    def record(mesh, trial, exits, observations):
        specimen = {}
        end, loss, paths = _column(mesh, trial, exits, observations, specimen=specimen)
        arrived = loss == -1
        ids = entering[arrived]
        # Consecutive launch IDs are exact pi rotations. Track them independently
        # before comparing losses, trajectories and mechanical landing slopes.
        if len(entering) % 2 or not np.array_equal(entering[::2] ^ 1, entering[1::2]):
            raise ValueError("Unpaired gun survivors in a round Microprobe field")
        if not np.array_equal(loss[::2], loss[1::2]):
            raise ValueError("Opposite emissions encountered different stops")
        pairs = end[arrived][::2]+end[arrived][1::2]
        audit.update(gun_exit_pairs=len(entering)//2, specimen_pairs=len(pairs),
                     max_opposite_xy_pm=float(np.linalg.norm(pairs[:, :2], axis=1).max()*1e12),
                     max_opposite_slope_rad=float(np.linalg.norm(pairs[:, 2:], axis=1).max()),
                     max_path_sum_pm=float(np.nanmax(np.linalg.norm(paths[::2]+paths[1::2], axis=-1))*1e12))
        np.savez_compressed(destination, end=end[arrived], ray_ids=ids, parent_ids=parents[ids],
                            current_uA=weights[ids], field_sha=trial["field_sha"], **specimen)
        return end, loss, paths

    result = evaluate_population(profile, mesh, table, *rays, column_runner=record, extra_observations_m=dense)
    return result, audit


def plot_study(output):
    """Plot any single study directory from its recorded sections and landed rays."""
    from matplotlib.figure import Figure
    from matplotlib.patches import Polygon, Rectangle

    summary = load_profile(output/"study.json")
    rows = [(i, row) for i, row in enumerate(summary["trials"]) if row.get("traces")]
    if not rows:
        return
    height = 2.9*len(rows)+1.7
    fig = Figure(figsize=(12, height), facecolor="white")
    fig.subplots_adjust(left=.066, right=.972, bottom=.90/height, top=1.-1.46/height,
                        wspace=.32, hspace=.60)
    fig.text(.065, 1.-.50/height, "Microprobe   /   Coupled nonlinear Mini and objective",
             size=17, weight="bold", color="#163451")
    fig.text(.065, 1.-.79/height, f"{summary['count']:,} launches     |     {summary['pitch_mm']} mm base mesh"
             "     |     Slopes and positions are mechanical quantities at the specimen.",
             size=10, color="#496478")
    grid = fig.subplots(len(rows), 3, squeeze=False, gridspec_kw={"width_ratios": [1, 1.85, 1.]})
    for axes, (i, row) in zip(grid, rows):
        shape, curve, spot = axes
        for ax in axes:
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#9bb2bf")
            ax.tick_params(labelsize=9, color="#9bb2bf")
        field = row["field"]
        trace = row["traces"][0]
        kind = "redesign" if row["redesign"] else "installed"
        recipe = load_profile(output/f"{kind}.json")
        for name, body in recipe["section_local_zr_mm"].items():
            if name.startswith("mini_condenser_"):
                points = np.asarray(body["zr_mm"])+[recipe["origin_mm"], 0.]
                shape.add_patch(Polygon(points, fc="#6c8a9f", ec="#193e55", lw=.8))
        pack = recipe["winding_packs_mm"][0]
        shape.add_patch(Rectangle((pack["start"]+recipe["origin_mm"], pack["inner"]),
                                  pack["stop"]-pack["start"], pack["outer"]-pack["inner"],
                                  fc="#e09554", ec="#a65119", lw=.8))
        shape.set(xlim=(1509, 1536), ylim=(8, 32), xlabel="z (mm)", ylabel="r (mm)")
        shape.set_aspect("equal")
        shape.set_title(f"{field['mini_turns']} turns  /  {row['mini_a']:.2f} A", size=11)
        with np.load(output/f"joint-{i}.npz", allow_pickle=False) as f:
            curve.axhline(0., color="#c8d4d9", lw=1.)
            curve.plot(1000*f["z_m"], f["bz_t"][:, 0], color="#006894", lw=2.)
        for key in ("Mini", "OL"):
            peak = field["peaks"][key]
            curve.annotate(f"{key}  {peak['bz_t']:+.3f} T", (peak["z_mm"], peak["bz_t"]),
                           xytext=(10, 0) if key=="Mini" else (-8, 0), textcoords="offset points",
                           ha="left" if key=="Mini" else "right", va="center", size=9, color="#006894")
        curve.set(xlim=(1480, 1601.5), ylim=(-1., 1.), xlabel="z from emitter (mm)", ylabel="Axial B (T)")
        curve.set_title(f"TL12 {trace['tl12_a']:.2f} A    /    OL {row['objective_a']:.3f} A", size=11)
        with np.load(output/trace["landings"], allow_pickle=False) as f:
            x, y = f["end"][:, :2].T*1.e6
            weight = f["current_uA"]
            spot.scatter(x, y, s=2.+7.*np.sqrt(weight/weight.max()), c="#007d73",
                         edgecolors="none", alpha=.56)
        spot.set(xlabel="x (µm)", ylabel="y (µm)")
        spot.set_aspect("equal", adjustable="datalim")
        metrics = trace["geometric_probe"]
        spot.set_title(f"D95 {metrics['d95_nm']*.001:.2f} µm, α95 {metrics['alpha95_mrad']:.3f} mrad",
                       size=11)
    fig.text(.065, .16/height, "Copper and iron envelopes at left. Each specimen plane uses its own spatial scale."
             " The upstream condenser and relay fields remain linear.", size=9.2, color="#496478")
    fig.savefig(output/"comparison.png", dpi=150)


def run(args):
    args.output.mkdir(exist_ok=False, parents=True)
    profile = load_profile(args.profile)
    req = load_profile(input_file(profile, "electrodes"))["request"]
    foil, = (r for r in req["rings"] if r["key"] == "condenser_aperture_2")
    mesh, table, *rays = prepare_population(profile, angular=True, count=args.count, seed=args.seed,
                                           record_gun=True, gun_cache=args.gun_cache)
    source = effective_source_mm(rays[0])
    study = WindowStudy(profile, table)
    split = SplitCondenser(profile, table, pitch_mm=.75, return_plate=True)
    model = Condenser(study, table, split, source, energy_ev=req["high_tension_v"],
                      foil_mm=500.*(foil["start_m"]+foil["stop_m"]), radius_mm=foil["inner_m"]*1000,
                      surface_mm=profile["specimen_upper_surface_z_mm"])
    settings = model.propose("micro_probe")
    objective = settings["OL"] if args.objective_a is None else args.objective_a
    print("Linear pencil", settings, flush=True)
    empty = {key: 0. for key in study.currents}
    z = mesh["z"]
    dense = z[(abs(z-1.5225) < .006) | (z > 1.568)]
    summary = dict(schema="mini-nonlinear-study-v1", count=args.count, seed=args.seed,
                   scope="Joint nonlinear Mini / objective, linear upstream and split C1/C2. "
                         "Geometric Microprobe only. No projector, thermal or power supply validation.",
                   pitch_mm=args.pitch_mm, effective_source_mm=source, reference=study.summary()["reference"],
                   upstream_linear_design_a=settings, trials=[])
    cases = []
    if not args.no_baseline:
        cases.append((False, settings["Mini"]))
    for current in args.installed_a:
        cases.append((False, current))
    for current in args.mini_a:
        cases.append((True, current))
    if not cases:
        raise ValueError("No trials selected")
    circuits = {}
    for index, (redesign, mini) in enumerate(cases):
        if redesign not in circuits:
            circuit = MiniObjective(profile, redesign=redesign, pitch_mm=args.pitch_mm)
            circuits[redesign] = circuit
            _save(args.output/("redesign.json" if redesign else "installed.json"), circuit.recipe)
        trial = dict(redesign=redesign, mini_a=mini, objective_a=objective)
        summary["trials"].append(trial)
        try:
            solution = circuits[redesign].solve(table, mini, objective)
        except ValueError as error:
            if not str(error).startswith("B-H data range exceeded"):
                raise
            trial.update(status="OUTSIDE_CURVE", error=str(error))
            _save(args.output/"study.json", summary)
            print(trial, flush=True)
            continue
        trial.update(field=solution.metadata, **calibrate_tl12(model, settings, solution, req["high_tension_v"]))
        print(trial, flush=True)
        np.savez_compressed(args.output/f"joint-{index}.npz", z_m=solution.z_m, radii_m=solution.radii_m,
                            bz_t=solution.bz_t, support=solution.support)
        trial["status"] = "PENCIL_ONLY"
        if not args.pencil_only:
            # Always trace the unretuned control. Log all roots but only spend
            # full runs on solutions with the last two predicted Microprobe waists.
            choices = [r["tl12_a"] for r in trial["candidates"]
                       if len(r["crossings_mm"]) == 6 and r["crossings_mm"][-2] > 1522.5]
            if not redesign and index == 0 and not args.no_baseline:
                choices.insert(0, settings["TL12"])
            trial["traces"] = []
            for number, tl12 in enumerate(choices):
                upstream = dict(settings, TL12=tl12, Mini=0., OL=0.)
                blank = compose_field(study, set_lenses(empty, upstream), split, round_only=True)
                combined = solution.apply(blank)
                path = args.output/f"landings-{index}-{number}.npz"
                measured, audit = _trace(profile, mesh, combined, rays, dense, path)
                report = dict(tl12_a=tl12, symmetry=audit, landings=path.name, **{k: measured[k] for k in (
                    "sample", "sample_nA", "geometric_probe", "field_sha256", "gun_crossovers",
                    "microprobe_crossovers", "observation_planes", "column_grid_nodes")})
                trial["traces"].append(report)
                trial["status"] = "TRACED"
                print(tl12, report["microprobe_crossovers"]["status"], report["geometric_probe"], flush=True)
        _save(args.output/"study.json", summary)
    plot_study(args.output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--profile", type=Path, default=default_fem_profile())
    parser.add_argument("--count", type=int, default=4096)
    parser.add_argument("--seed", type=int, default=1249)
    parser.add_argument("--gun-cache", type=Path)
    parser.add_argument("--pitch-mm", type=float, default=1.25)
    parser.add_argument("--objective-a", type=float)
    parser.add_argument("--mini-a", type=float, nargs="*", default=[72.])
    parser.add_argument("--installed-a", type=float, nargs="*", default=[])
    parser.add_argument("--no-baseline", action="store_true")
    parser.add_argument("--pencil-only", action="store_true")
    limit_worker()
    run(parser.parse_args())
