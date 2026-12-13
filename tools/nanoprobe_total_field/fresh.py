"""Build a new tip-to-specimen trace from installed fields and a live cathode definition."""
import hashlib
import json
import secrets

import numpy as np

from common import read, sha
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.population import population_plan
from temsim.fem.optical_controls import PROJECTOR_CONTROLS, read_controls, windings
from temsim.fem.probe_screen import validate_targets
from temsim.fem.profiles import (
    TIP_PAIR_SCHEMA, fem_beam_condition, fem_illumination_mode, input_file, paired_tip_population,
    validate_active_fem_profile, validate_gun_handoff,
)
from temsim.fem.window_study import WindowStudy
from temsim.fem.transport_geometry import column_reference_grid, gun_transport_geometry
from temsim.module_manifest import read_document
from temsim.optics.electron_gun.tip_assembly import model_from_part
from temsim.optics.electron_gun.tip_surface import emit_surface
from temsim.physics.fei_tip_transport import REST_EV


def _asset(path):
    return {"path": str(path.resolve()), "sha256": sha(path)}


def _write(path, data):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, allow_nan=False)
        stream.write("\n")
    return _asset(path)


def write_tip_source(point, directory, request):
    """Only installed physical inputs enter this launch. Never load a previous seed NPZ."""
    cathode = request["cathode_geometry"]
    parts = read_document(input_file(point, "gun_manifest"))["parts"]
    tip, = (part for part in parts if part["key"] == "feg_tip")
    model = model_from_part(tip)
    if model is None or any(not np.isclose(getattr(model.geometry, key), cathode[key], rtol=0., atol=1.e-10)
                            for key in ("apex_radius_nm", "cone_half_angle_deg", "shank_length_um")):
        raise ValueError("The emitting surface and the solved FEM cathode differ")
    count = point["source_count"]
    position, direction, energy, weight = emit_surface(model, count)
    if np.hypot(position[:, 0], position[:, 1]).max() > cathode["emission_support_radius_nm"] * 1.e-9:
        raise ValueError("Emission exceeds the support of the solved cathode")
    ratio = energy / REST_EV
    momentum = np.sqrt(ratio * (2. + ratio))[:, None] * direction
    current = weight * (point["source_current_uA"] / weight.sum())
    phase, current, digest = paired_tip_population(np.column_stack((position, momentum)), current,
                                                  sampling=TIP_PAIR_SCHEMA)

    z = column_reference_grid(request, point["specimen_upper_surface_z_mm"])
    seeds = directory / "tip-source.npz"
    with seeds.open("xb") as stream:
        np.savez(stream, phase=phase, weight_uA=current, z=z, source_ids=np.arange(count),
                 source_sampling=TIP_PAIR_SCHEMA)
    point["assets"]["original_source"] = _asset(seeds)
    record = dict(gun_transport_geometry(request), electric_request_sha256=point["electrode_request_sha256"],
                  source_file_sha256=point["assets"]["original_source"]["sha256"],
                  source_sampling=TIP_PAIR_SCHEMA, source_phase_current_sha256=digest,
                  generation="installed-curved-tip-v1", source_current_uA=point["source_current_uA"],
                  surface=model.to_dict())
    point["assets"]["source_profile"] = _write(directory / "tip-source.json", record)
    point["seed_source_sha256"] = digest


def _apply_currents(point, directory, settings, receipt, *, inset_mm=0., winding_half_turn=False):
    if not isinstance(settings, dict):
        raise ValueError("Expect a mapping of FEM winding names to signed amperes")
    updates = {}
    for lens, value in settings.items():
        if type(value) not in (int, float) or not np.isfinite(value):
            raise ValueError(f"Unknown winding or invalid current: {lens}")
        for key in windings(point["current_A"], lens):
            if key in updates:
                raise ValueError(f"Duplicate winding: {key}")
            updates[key] = float(value)
    if not winding_half_turn and not inset_mm and all(point["current_A"][key] == value for key, value in updates.items()):
        return

    study = WindowStudy(point, load_bore_table(point, "column"), inputs_only=True,
                        winding_half_turn=winding_half_turn)
    config = study.summary()
    # D/I/P1/P2 are beyond the specimen and use a separate axial basis. Keep
    # the incident field hash unchanged if only an imaging current changes.
    incident = {k: v for k, v in updates.items() if k.split("/")[0] not in PROJECTOR_CONTROLS.values()}
    polar = study.compose(incident, residual_fraction=config["residual_fraction"],
                          smoothing_mm=config["edge_smoothing_mm"], inset_mm=inset_mm)
    identity = str(polar["field_sha"])
    # The shield at the exit confines all of these contributions to the column.
    # Preserve the gun samples exactly and bind both tables to the new identity.
    gun_table = load_bore_table(point, "gun")
    gun_table["field_sha"] = np.array(identity)
    assets = point["assets"]
    case = point["case"]
    for name, table in (("gun", gun_table), ("column", polar)):
        path = directory / f"{case}-{name}.npz"
        np.savez_compressed(path, **table)
        assets[name + "_table"] = _asset(path)
        receipt[name + "_table_sha256"] = assets[name + "_table"]["sha256"]
    recipe = read(input_file(point, "geometry_recipe"))
    point["current_A"].update(updates)
    recipe["current_A"] = point["current_A"]
    point["solution_sha256"] = receipt["solution_sha256"] = identity
    composition = dict(method="linear-winding-superposition", reference=config["reference"],
                       updates_A=updates, solution_sha256=identity)
    if inset_mm:
        composition.update(edge_taper="inward_cosine", inset_mm=inset_mm)
    point["linear_composition"] = receipt["linear_composition"] = composition
    assets["geometry_recipe"] = _write(directory / "magnetic-input.json", recipe)
    assets["solution_receipt"] = _write(directory / f"{case}.json", composition)
    assets["table_receipt"] = _write(directory / f"{case}-bore.json", receipt)
    # No derived full-domain 3D field or material solution is claimed.
    for name in ("solution", "field_section", "field_section_receipt"):
        assets.pop(name, None)


def _angular_changes(directory, case, grid):
    """Current-weighted changes of direction between fixed planes for specimen arrivals."""
    with np.load(directory / f"{case}-trace.npz", allow_pickle=False) as data:
        arrived = data["loss"] == -1
        ids = data["ids"][arrived]
        names = list(data["plane_names"])
        states = data["plane_states"]
        w = data["weights"][ids]
    for edge in grid["edges"]:
        if not len(ids):
            continue
        a, b = (states[arrived, names.index(edge[label]), 2:4] for label in ("before_plane", "after_plane"))
        # atan2(|p1 x p2|, p1 . p2) with unnormalised directions (tx, ty, 1).
        cross_z = a[:, 0]*b[:, 1] - a[:, 1]*b[:, 0]
        theta = np.arctan2(np.sqrt(np.sum((a-b)**2, axis=1) + cross_z**2), 1. + np.sum(a*b, axis=1))
        edge.update(specimen_turn_rms_mrad=float(np.sqrt(np.average(theta**2, weights=w))*1e3),
                    specimen_turn_max_mrad=float(theta.max()*1e3))
    return hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()


def trace(directory, manifest, transport_directory, settings, seed, *, audit=None,
          through=False, voltage_kv=None):
    from report import summarize
    from trial import column, gun, source

    point = read(manifest)
    point.pop("inputs_only", None)
    if point["format"] != "nanoprobe-total-field-v1" or "linear_composition" in point:
        raise ValueError("Fresh tracing needs a native total-field FEM input")
    directory.mkdir(parents=True, exist_ok=False)
    print("Fresh FEM | Checking the installed field and instrument definitions", flush=True)
    # Keep only production field definitions. Every particle file is created here.
    for key in ("source_phase_current_sha256", "seed_source_sha256", "mesh_comparison", "population"):
        point.pop(key, None)
    assets = point["assets"] = {
        name: entry for name, entry in point["assets"].items() if name.startswith("linked/") or name in {
            "gun_manifest", "column_manifest", "recording_manifest", "starting_refinement", "geometry_recipe",
            "excitation", "electric_fem", "electrodes", "solution_receipt", "gun_table", "column_table",
            "table_receipt", "winding_basis", "field_section", "field_section_receipt", "mesh", "mesh_recipe",
            "solution", *point["constitutive_curves"],
        }
    }
    receipt = validate_active_fem_profile(point, inputs_only=True)
    validate_gun_handoff(point)
    mode, condition = fem_illumination_mode(point), fem_beam_condition(point)
    excitation = read(input_file(point, "excitation"))
    if audit is not None:
        if (not isinstance(audit, dict) or set(audit) != {"seed", "substeps", "inset_mm"}
                or seed is not None or type(audit["seed"]) is not int or not 0 <= audit["seed"] <= 2147483600
                or type(audit["substeps"]) is not int or audit["substeps"] not in (1, 2)
                or type(audit["inset_mm"]) not in (float, int) or audit["inset_mm"] not in (0., 1.)):
            raise ValueError("Invalid field-interface audit parameters")
        seed = audit["seed"]
        point["audit_settings"] = audit
    _apply_currents(point, directory, settings, receipt, inset_mm=audit["inset_mm"] if audit else 0.)
    targets = validate_targets(condition, point.get("targets"))
    plan = population_plan(mode, point["source_count"], seed=secrets.randbelow(2**31) if seed is None else seed)
    excitation.update(static_currents_A=point["current_A"], population=plan, targets=targets)
    if voltage_kv is not None:
        excitation["gun_lens_voltage_kv"] = voltage_kv
    assets["excitation"] = _write(directory / "excitation.json", excitation)
    point.update(population=plan, targets=targets, illumination_mode=mode, beam_condition=condition,
                 source_sampling=TIP_PAIR_SCHEMA, qualification="New tip emission through solved FEM bore fields.")
    print("Fresh FEM | Generating a new curved-tip population", flush=True)
    if voltage_kv is None:
        write_tip_source(point, directory, read(input_file(point, "electrodes"))["request"])
    else:
        from gun_voltage_live import set_gun_voltage
        set_gun_voltage(point, directory, manifest, voltage_kv)
    case = point["case"]
    with transport_directory(point) as base:
        source_receipt, _ = source(base, paired=True, population=plan)
        point["source_phase_current_sha256"] = source_receipt["source_phase_current_sha256"]
        print(f"Fresh FEM | Tracing {point['source_count']:,} newly emitted particles in the gun", flush=True)
        gun(case, directory, base, population=plan, record_individual=True)
        print("Fresh FEM | Tracing the column to the specimen", flush=True)
        differential = None
        if through:
            from matching_live import LiveDifferential
            differential = LiveDifferential(point)
        grid = column(case, directory, base, population=plan, record_individual=True, audit=audit,
                      differential=differential)
        if audit:
            from temsim.fem.field_interfaces import field_interfaces
            print("Fresh FEM | Comparing electric and magnetic field boundaries", flush=True)
            interfaces = field_interfaces(base, point, inset_mm=audit["inset_mm"])
            arrived_sha = _angular_changes(directory, case, grid)
        print("Fresh FEM | Checking particle and current balance and preparing the Ray Diagram", flush=True)
        result = summarize(case, directory, base, population=plan, targets=targets, plots=False)
    if not np.isclose(point["source_current_uA"], result["emitted_nA"]/1000., rtol=1.e-12, atol=0.):
        raise ValueError("The new trace does not conserve the emitted current")
    if not np.isclose(point["specimen_upper_surface_z_mm"], result["sample_z_mm"], rtol=0., atol=1.e-10):
        raise ValueError("The new trace does not end at the specimen surface")
    point["specimen_upper_surface_z_mm"] = result["sample_z_mm"]
    point["source_current_uA"] = result["emitted_nA"]/1000.
    result["fresh_current_A"] = read_controls(point["current_A"])
    result["source_generation"] = "installed-curved-tip-v1"
    if through:
        from downstream_live import extend_to_camera
        print("Fresh FEM | Propagating the specimen arrivals through the axial projector fields", flush=True)
        try:
            result["downstream"] = extend_to_camera(directory, point, result)
        except (OSError, KeyError, ValueError, ArithmeticError, RuntimeError) as exc:
            # Keep the independent incident result available and make the failed leg explicit.
            result["downstream"] = dict(status="unavailable", reason=str(exc))
        if result["downstream"]["status"] == "complete":
            assets["downstream_paths"] = _asset(directory / f"{case}-downstream.npz")
            from matching_live import matching_report
            result["downstream"]["matching"] = matching_report(directory, case, result, differential)
            result["downstream"]["matching"]["differential"] = differential.report
    if audit:
        result["interface_audit"] = dict(settings=audit, grid=grid, fields=interfaces,
                                         specimen_ids_sha256=arrived_sha)
    if "linear_composition" in point:
        result["linear_composition"] = point["linear_composition"]
    (directory / f"{case}-result.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                                  encoding="utf-8")
    for key, suffix in (("result", "result.json"), ("ray_paths", "ray-paths.npz"),
                        ("specimen_data", "landings.npz"), ("losses", "intercepts.csv"),
                        ("centroid_data", "centroid.csv")):
        assets[key] = _asset(directory / f"{case}-{suffix}")
    validate_active_fem_profile(point)
    _write(directory / "working-point.json", point)
