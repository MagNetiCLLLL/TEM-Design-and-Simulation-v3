"""Independent fixed-current Large Angle validation with a physical C1 insert."""
from pathlib import Path
import numpy as np
from temsim.fem.large_angle import c1_insert
from temsim.fem.objective_grid import refine_mesh
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.resources import limit_worker

if __package__:
    from .gun_exit_cache import cached_gun
    from .population_trace import GUN_STEP_SCALE, _budgets, _gun
    from .sampling_study import prepare_launches
else:
    from gun_exit_cache import cached_gun
    from population_trace import GUN_STEP_SCALE, _budgets, _gun
    from sampling_study import prepare_launches


def _pool_current(weights, budgets, source_uA):
    """Each independent angular net represents the entire source before pooling."""
    count = sum(budgets)
    start = 0
    for n in budgets:
        weights[start:start+n] *= n/count
        start += n
    if len(weights) != count or not np.isclose(weights.sum(), source_uA, rtol=1.e-12, atol=0.):
        raise ValueError("Angular quadrature changed the emitted current")


def incident(profile, cache, count, seed, diameter, *, capture_display=False):
    """Rescore every launch using a passive insert in the existing C1 ring."""
    budgets = _budgets(count)
    display = {}
    request = load_profile(input_file(profile, "electrodes"))["request"]
    c1, = [r for r in request["rings"] if r["key"] == "C1_aperture"]
    previous = np.array([c1[k] for k in ("start_m", "stop_m", "inner_m", "outer_m")])
    info = dict(start_mm=1e3*previous[0], stop_mm=1e3*previous[1],
                installed_diameter_um=2e6*previous[2], clear_diameter_um=diameter)

    def solve(phase, weights, electric, magnetic, stops, exit_m):
        # Pool before the gun crossing, cache identity and all aperture losses.
        _pool_current(weights, budgets, profile["source_current_uA"])
        revised, i = c1_insert(stops, c1, diameter)
        print("C1 stop", i, previous, "->", revised[i], flush=True)
        events, exits, crossing = cached_gun(cache, profile, _gun, phase, weights, electric, magnetic,
                                              revised, exit_m, step=GUN_STEP_SCALE, record=True, seed=seed)
        if capture_display:
            from temsim.fem.gun_beam import GunTrace
            display["gun_trace"] = GunTrace(phase, electric, magnetic, revised, exit_m, GUN_STEP_SCALE, events)
        info.update(stop_index=int(i), intercepted=int((events == i).sum()),
                    intercepted_nA=float(1e3*weights[events == i].sum()))
        return events, exits, crossing

    mesh, table, exits, ids, rows, weights, parents, _ = prepare_launches(profile, budgets, 1, seed, gun_trace=solve)
    mesh["population"] = dict(method="angular_quadrature", runs=rows)
    mesh.update(display)
    return mesh, table, (exits, ids, weights, parents), info


def record_plan(plan, report, output):
    """Distinguish fixed-current repeats from the feedback run that set the currents."""
    import json
    info = report["fixed_current_validation"]
    replay = dict(plan, count=info["count"], seed=info["seed"], focus_calibration=None,
                  c1_diameter_um=info["c1_stop"]["clear_diameter_um"],
                  fixed_current_source=info["proposal_sha256"])
    for key in ("coupled", "pencil", "effective_source_mm"):
        replay.pop(key, None)
    report["illumination"] = replay
    for name, data in (("proposal", replay), ("result", report)):
        (output / (name + ".json")).write_text(json.dumps(data, indent=2, allow_nan=False)+"\n",
                                                encoding="utf-8")


def _outer_preview(report, x, intensity, rays):
    """Report the same angular projection and radial cuts as the paired outer study."""
    if __package__:
        from .geometric_wave import geometry
        from .objective_wave import _tails
    else:
        from geometric_wave import geometry
        from objective_wave import _tails
    metrics = report["wave_probe"]
    metrics["tails"] = _tails(x, intensity, metrics["centroid_xy_nm"])
    try:
        terms = geometry(rays)["polar"]["fits"]["9"]["terms"]
        report["outer_terms"] = {k: terms[k] for k in ("C83", "C90")}
    except (ValueError, np.linalg.LinAlgError) as error:
        report["outer_terms_error"] = str(error)


def attach_wave(report, output, *, outer=False):
    """Reconstruct the wave from this exact trace, preserving a failed geometric test."""
    import hashlib
    from temsim.fem.large_angle_wave import reconstruct
    from temsim.fem.threefold import ThreefoldMerit

    path = output / "landings.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != report["landings_sha256"]:
        raise ValueError("Specimen archive no longer matches the trace")
    with np.load(path, allow_pickle=False) as source:
        rays = dict(source)
    if (not np.isclose(float(rays["entrance_z_m"]), .860, rtol=0., atol=1.e-10)
            or len(rays["end"]) != report["sample"]):
        raise ValueError("Missing the corresponding entrance states at 860 mm")
    if len(rays["end"]) < 130:
        raise ValueError("Too few specimen arrivals to determine a threefold wave pupil")
    merit = ThreefoldMerit(rays["entrance"], rays["energy_eV"], rays["current_uA"])
    report["threefold_diagnostics"] = merit.measure(rays["end"])
    metrics, intensity = reconstruct(rays)
    if not np.isclose(metrics["sample_pA"], report["geometric_probe"]["sample_pA"], rtol=1.e-10, atol=0.):
        raise ValueError("Wave current does not match the geometric trace")
    wave = output / "wave_probe.npz"
    x = (np.arange(metrics["pixels"])-metrics["pixels"]//2)*metrics["pitch_nm"]
    with wave.open("xb") as stream:
        np.savez_compressed(stream, x_nm=x, intensity_uA=intensity, landings_sha256=report["landings_sha256"])
    report["wave_probe"] = metrics
    report["wave_sha256"] = hashlib.sha256(wave.read_bytes()).hexdigest()
    if outer:
        _outer_preview(report, x, intensity, rays)
    print("Wave D50 / D95 (nm)", metrics["d50_nm"], metrics["d95_nm"], metrics["warnings"], flush=True)


def validate(plan_path, output, cache, count=16384, seed=8107, diameter=200., *, profile=None):
    """Run the full unfiltered population against a saved field, with no refocusing."""
    import hashlib
    import json

    from temsim.fem.illumination import restrict_aperture
    from temsim.fem.symmetry import trial_fields
    if __package__:
        from .illumination import trace
    else:
        from illumination import trace

    if profile is None:
        profile = load_profile(default_fem_profile())
    plan = load_profile(plan_path)
    if (plan["mode"] != "nano_probe_large_angle" or plan["geometry"] != "installed"
            or plan.get("split") is not None or plan.get("round_only")):
        raise ValueError("An installed full-field Large Angle proposal is required")
    if output.exists():
        raise FileExistsError(output)
    trial, c2_diameter = trial_fields(profile, plan)
    mesh, _, rays, info = incident(profile, cache, count, seed, diameter, capture_display=True)
    mesh = refine_mesh(mesh, plan.get("objective_field"))
    mesh["capture_large_angle_entrance"] = True
    mesh["cc_calibration"] = "cc_correction" in plan
    mesh["resolve_early_waists"] = "threefold_correction" in plan or mesh["cc_calibration"]
    request = load_profile(input_file(profile, "electrodes"))["request"]
    foil, = [r for r in request["rings"] if r["key"] == "condenser_aperture_2"]
    restrict_aperture(mesh, foil, c2_diameter)
    with np.load(cache, allow_pickle=False) as archive:
        identity = json.loads(str(archive["identity"]))
        info.update(stops_sha256=identity["stops"], cache_checksum=str(archive["checksum"]),
                    source_launches_sha256=identity["launches"])
    output.mkdir(parents=True)
    report = trace(profile, mesh, trial, rays, foil, output)
    selected = report["large_angle_crossovers"]
    n = sum(len(item["waist_z_mm"]) for item in selected["intervals"].values())
    report["fixed_current_validation"] = dict(
        schema="large-angle-aperture-v1", count=count, seed=seed, c1_stop=info, c2_diameter_um=c2_diameter,
        proposal_sha256=hashlib.sha256(plan_path.read_bytes()).hexdigest(), current_A=plan["current_A"],
        lenses_A=plan["lenses_A"], training_count=plan["count"], training_seed=plan["seed"],
        column_waists=n,
        assumption="Passive C1 insert at the existing foil faces. The electric and magnetic fields are "
                   "unchanged. Every gun survivor enters the original column. No current or focus adjustment.")
    if "objective_field" in plan:
        field_model = ("The linear FEM solution including the objective coils"
                       if plan["objective_field"].get("schema") == "objective-coil-fem-v1"
                       else "The linear FEM field plus the objective vacuum boundary target")
        report["fixed_current_validation"]["assumption"] = (
            "Fixed passive C1 and C2 inserts. All gun survivors enter the column. "
            f"{field_model} is held fixed throughout. "
            "No refocusing, current rescaling, energy filtering or post-selection.")
    for name in ("landings", "paths"):
        report[name+"_sha256"] = hashlib.sha256((output / (name+".npz")).read_bytes()).hexdigest()
    if any(key in plan for key in ("threefold_correction", "higher_order_correction", "cc_correction")):
        if __package__:
            from .cc_measure import measure_pencil
        else:
            from cc_measure import measure_pencil
        try:
            report["fixed_exit_cc"] = measure_pencil(profile, mesh, rays[0], plan, trial)
            print("Fixed gun-exit Cc (mm)", report["fixed_exit_cc"]["cc_mm"], flush=True)
        except ValueError as error:
            report["cc_error"] = str(error)
            print("Cc unavailable", error, flush=True)
        try:
            attach_wave(report, output, outer="outer_correction" in plan)
        except ValueError as error:
            # A folded or inadequately sampled pupil has no single-wave solution.
            # Keep its actual geometric transmission, diagnostics and failed status.
            report["wave_error"] = str(error)
            print("Wave reconstruction unavailable", error, flush=True)
    record_plan(plan, report, output)
    print("Gun", report["gun_crossovers"]["status"], "column", selected["status"], n, "waists", flush=True)
    print(report["geometric_probe"], flush=True)
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("proposal", type=Path, help="Fixed-current illumination proposal.json")
    parser.add_argument("output", type=Path, help="Unused validation directory")
    parser.add_argument("--gun-cache", type=Path, required=True, help="Gun cache unique to the launch and stop")
    parser.add_argument("--c1-um", type=float, default=200., help="C1 clear diameter in micrometres")
    parser.add_argument("--count", type=int, default=16384)
    parser.add_argument("--seed", type=int, default=8107)
    args = parser.parse_args()
    limit_worker()
    validate(args.proposal, args.output, args.gun_cache, args.count, args.seed, args.c1_um)


if __name__ == "__main__":
    main()
