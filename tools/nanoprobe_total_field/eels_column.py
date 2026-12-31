"""Fresh Normal B emission through vacuum or Si [110] into the fixed EELS relay."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from temsim.fem import eels_relay, eels_silicon, eels_vacuum, illumination_mesh, normal_default, projector_mesh
from temsim.fem.profiles import default_fem_profile, input_file, load_profile, validate_active_fem_profile
from temsim.fem.projector import objective_current, trial_trace
from temsim.fem.ray_paths import incident_lens_markers, load_illumination_paths, representative_indices
from temsim.fem.resources import limit_worker
from temsim.module_manifest import read_document
from temsim.paths import BUNDLED_SI_CIF, project_root
from temsim.physics.fem_source_sampling import angular_budgets


EMITTED_COUNTS = (
    normal_default.COUNT,
    131_072,
    2 * normal_default.COUNT,
    4 * normal_default.COUNT,
    524_288,
    1_048_576,
    1_179_648,
    1_310_720,
)


def add_source_flags(parser):
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cold-feg", action="store_true", help="Young total-energy sampling in vacuum")
    group.add_argument("--mg-feg", action="store_true", help="Murphy-Good field emission in vacuum")


def source_options(*, cold_feg=False, mg_feg=False):
    if cold_feg and mg_feg:
        raise ValueError("Choose only one Cold FEG law")
    if mg_feg:
        return dict(mg_feg=True)
    return dict(cold_feg=True) if cold_feg else {}


def _sampling(emitted, source_seed=normal_default.SEED, *, cold_feg=False, mg_feg=False):
    """Rebuild the requested gun law and its complete Sobol partition."""
    if type(emitted) is not int or emitted not in EMITTED_COUNTS:
        raise ValueError(f"Choose an EELS emission count in {EMITTED_COUNTS}")
    if type(source_seed) is not int or not 0 <= source_seed < 2**31:
        raise ValueError("Expected a non-negative 31-bit source seed")
    if source_options(cold_feg=cold_feg, mg_feg=mg_feg):
        if mg_feg:
            from temsim.physics.mg_emission import sampling
        else:
            from temsim.physics.cold_feg_sampling import sampling

        return sampling(emitted, source_seed)
    return dict(
        method="angular_quadrature",
        runs=[dict(emitted=size, seed=source_seed + i) for i, size in enumerate(angular_budgets(emitted))],
    )


def _input_digest(profile, *, vacuum=False, mono=False, cold_sampling=None, mg_relay=None):
    """Resolve actual beam, sample and outlet inputs without re-solving a field."""
    files = (
        "physics/fem_normal.json",
        "physics/eels_relay.json",
        "physics/normal_projector_cartridge.json",
        "physics/normal_projector_zoom.json",
        "physics/image_hex.json",
        "instruments/project_and_recording_system/EnergyFilter.toml",
        "subassemblies/detector_chamber.toml",
        "subassemblies/energy_filter.toml",
        "subassemblies/projector_stack.toml",
    )
    if mg_relay is None:
        files += ("physics/dual_gap.json",)
    material = {name: (project_root() / "configs" / name).read_text(encoding="utf8") for name in files}
    material.update(
        source=profile["source_phase_current_sha256"],
        field=profile["solution_sha256"],
        electric=profile["electrode_request_sha256"],
    )
    if mg_relay is not None:
        # Bind the resolved winding map, independent of JSON key order
        # and of future changes to the ordinary Normal B preset.
        material["mg_relay"] = mg_relay
    if cold_sampling is not None:
        if not vacuum:
            raise ValueError("Cold FEG calibration requires vacuum")
        # Preserve the historical digest for the installed angular quadrature.
        material["cold_feg_sampling"] = cold_sampling
    if vacuum:
        material["specimen"] = "vacuum-mono-object" if mono else "vacuum"
    else:
        name = "specimens/10_si_110.toml"
        material[name] = (project_root() / "configs" / name).read_text(encoding="utf8")
        material["cif"] = hashlib.sha256(BUNDLED_SI_CIF.read_bytes()).hexdigest()
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode("utf8")).hexdigest()


def _record_options(record):
    from temsim.physics.cold_feg_sampling import METHOD as young
    from temsim.physics.mg_emission import METHOD as mg

    recipe = record.get("source_sampling")
    if not isinstance(recipe, dict) or recipe.get("method") not in ("angular_quadrature", young, mg):
        raise ValueError("Unknown EELS emission method")
    return source_options(cold_feg=recipe["method"] == young, mg_feg=recipe["method"] == mg)


def verify_source(record, arrays, *, profile=None):
    """Bind the chosen gun law and independent seeds to the actual column or detector packet."""
    options = _record_options(record)
    expected = _sampling(record["emitted"], record["illumination_seed"], **options)
    if record["source_sampling"] != expected:
        raise ValueError("EELS source sample differs from the requested emission count or seed")
    if profile is None:
        profile = load_profile(default_fem_profile())
    # Prior MG exposures used the original B relay. Their original input
    # digest and the copy embedded with the hits must still agree.
    if "mg_relay" in record and (
        not options.get("mg_feg") or record["mg_relay"] != normal_default.mg_relay(profile)
    ):
        raise ValueError("EELS matched relay differs from the regulated gun or installed currents")
    digest = _input_digest(
        profile, vacuum=eels_vacuum.is_vacuum(record), mono=eels_vacuum.is_mono(record),
        cold_sampling=expected if options else None, mg_relay=record.get("mg_relay"),
    )
    if (
        record.get("source_sha256") != profile["source_phase_current_sha256"]
        or record.get("column_inputs_sha256") != digest
        or bool(options) != ("cold_feg_inputs_sha256" in arrays)
        or (options and not np.array_equal(arrays["cold_feg_inputs_sha256"], digest))
    ):
        raise ValueError("EELS source or column inputs changed")
    return bool(options)


def _markers(profile, report, geometry, *, vacuum=False):
    markers = incident_lens_markers(profile, report)
    for module, offset in (("gun_manifest", 0.0), ("column_manifest", profile["gun_exit_z_mm"])):
        doc = read_document(input_file(profile, module))
        apertures = {
            "feg_c1_aperture": "C1 aperture",
            "feg_dpa_aperture": "Gun DPA",
            "condenser_aperture_2": "C2 aperture",
            "condenser_aperture_3": "C3 aperture",
        }
        for part in doc["parts"]:
            if part["key"] in apertures:
                markers.append((offset + part["optical_reference_local_z_mm"], apertures[part["key"]]))
    markers.append((geometry.sample_z_mm, "OL · vacuum" if vacuum else "OL · specimen"))
    labels = {
        "objective_aperture": "OL aperture [out]",
        "selected_area_aperture": "SA aperture [out]",
        "projection_chamber_dpa_aperture": "DPA aperture",
        "camera": "Camera [out]",
    }
    for key in ("TL11", "HX1", "TL12", "HX2", "HP1", "TL21", "TL22", "HP2", "DP", "ADL"):
        labels[key] = "Image ADL" if key == "ADL" else key
    markers.extend((geometry.planes_mm[k], title) for k, title in labels.items())
    markers.extend((v, k) for k, v in geometry.lens_z_mm.items() if k != "OL")
    return sorted(markers)


def _join(illumination, selected, ids, stops, z, paths):
    keep = illumination.groups == 3
    if (
        not np.array_equal(illumination.source_ids[keep], ids[selected])
        or not np.isclose(illumination.z_mm[-1], z[0], rtol=0.0, atol=1.0e-9)
        or not np.allclose(illumination.xy_mm[keep, -1], paths[:, 0], rtol=1.0e-6, atol=1.0e-12)
    ):
        raise ValueError("EELS trajectories do not meet at the specimen")
    groups = illumination.groups.copy()
    groups[keep] = np.where(stops[selected] == -1, 4, 3)
    axis = np.r_[illumination.z_mm[:-1], z]
    xy = np.full((len(groups), len(axis), 2), np.nan)
    xy[:, : len(illumination.z_mm)] = illumination.xy_mm
    xy[keep, len(illumination.z_mm) - 1 :] = paths
    return dict(path_ids=illumination.source_ids, groups=groups, z_mm=axis, xy_mm=xy)


def continue_trace(
    out, beam, profile, tracer, projector, *, seed=91903, vacuum=False, mono=False,
    cold_feg=False, mg_feg=False,
):
    if mono and not vacuum:
        raise ValueError("Monoenergetic calibration requires vacuum")
    options = source_options(cold_feg=cold_feg, mg_feg=mg_feg)
    if options and not vacuum:
        raise ValueError("Cold FEG calibration requires vacuum")
    illumination_lock = illumination_mesh.verify_normal_mesh(beam, **options)
    projector_mesh.verify_receipt(projector)
    report, rays = trial_trace(beam, profile)
    if (
        not normal_default.matches_b_projector(report, profile)
        or report["illumination"]["mode"] != normal_default.MODE
        or objective_current(profile, report) != projector["currents_a"]["OL"]
    ):
        raise ValueError("Expected the calibrated Normal B launch and matching objective")
    display = load_illumination_paths(beam, report)
    ids = rays["ray_ids"]
    if len(np.unique(ids)) != len(ids) or (ids < 0).any() or (ids >= report["emitted"]).any():
        raise ValueError("Duplicate or out-of-range launch IDs")
    selected = representative_indices(np.arange(len(ids)), 64)
    order = np.r_[selected, np.setdiff1d(np.arange(len(ids)), selected)]
    amps = rays["current_uA"]
    incident = rays["energy_eV"]
    if vacuum:
        reference = projector["probe_reference_ev"] if mono else None
        states, events, specimen = eels_vacuum.pass_through(rays["end"], incident, mono_ev=reference)
        if mono:
            incident = np.full(len(ids), reference, dtype=float)
        setting = f"mono at {reference:.9f} eV" if mono else "source energy spread"
        print(f"Vacuum · {len(ids):,} rays at the object plane · {setting}", flush=True)
    else:
        states, events, specimen = eels_silicon.scatter(rays["end"], rays["energy_eV"], seed=seed)
        print(f"Si [110] exits {len(ids)} · nonzero losses {specimen['lost_energy']}", flush=True)
    energy = incident - events["loss_ev"]
    states[:, :2] *= 1000.0
    traced, code, end_z, z, paths, checks = eels_relay.trace(
        tracer,
        states[order],
        energy[order],
        len(selected),
        projector["drift_mm"],
        projector["drift_radius_mm"],
    )
    inverse = np.argsort(order)
    stops = code[inverse]
    live = order[code == -1]
    if not len(live):
        raise ValueError("No electron reached the energy selector")
    joined = _join(display, selected, ids, stops, z, paths)
    names = [s["key"] for s in projector["stops"]] + ["filter_adapter"]
    losses = {}
    for i in np.unique(stops[stops != -1]):
        name = "turned" if i == -3 else names[i]
        losses[name] = losses.get(name, 0) + int(np.sum(stops == i))
    entrance = traced[code == -1]
    mg_relay = None
    if mg_feg:
        mg_relay = dict(schema=report["illumination"]["relay_id"], current_A=report["illumination"]["current_A"])
    record = dict(
        schema="normal-b-eels-column-v2",
        illumination_mesh=illumination_lock,
        reference_ev=projector["probe_reference_ev"],
        column_inputs_sha256=_input_digest(
            profile, vacuum=vacuum, mono=mono, cold_sampling=report["source_sampling"] if options else None,
            mg_relay=mg_relay,
        ),
        passed_projector=len(live),
        passed_projector_pA=float(amps[live].sum() * 1.0e6),
        entrance_z_mm=float(z[-1]),
        sample_z_mm=float(z[0]),
        specimen=specimen,
        incident_sha256=report["landings_sha256"],
        illumination_sha256=report["field_sha256"],
        source_sha256=report["source_sha256"],
        paths_sha256=report["paths_sha256"],
        projector=projector,
        illumination_seed=report["illumination"]["seed"],
        source_sampling=report["source_sampling"],
        geometric_probe=report["geometric_probe"],
        blocked=losses,
        checks=checks,
        markers=_markers(profile, report, tracer.geometry, vacuum=vacuum),
        scope="Each launch is a single weighted FEM trajectory. Counts are unweighted, "
        "currents retain absolute emission weights. "
        + ("Vacuum, no specimen." if vacuum else "Projected Si scattering."),
    )
    if mg_feg:
        record["mg_relay"] = mg_relay
    for key in ("emitted", "gun_exit", "C2_transmitted", "sample"):
        record[key] = report[key]
        record[key + "_pA"] = report[key + "_nA"] * 1.0e3
    arrays = dict(
        entrance=entrance,
        energy_ev=energy[live],
        current_uA=amps[live],
        source_ids=ids[live],
        incident_ev=incident[live],
        specimen_ids=ids,
        specimen_current_uA=amps,
        specimen_incident_ev=incident,
        specimen_loss_ev=events["loss_ev"],
        specimen_out_mm=states,
        projector_stop=stops,
        projector_stop_z_mm=end_z[inverse],
        **{k: v[live] for k, v in events.items()},
        **joined,
    )
    if options:
        # This value travels with the electrons through the joint selector exposure.
        arrays["cold_feg_inputs_sha256"] = np.asarray(record["column_inputs_sha256"])
    if mono:
        record["scope"] += " Kinetic energy set to the relay reference at the empty object plane."
        arrays["pre_calibration_ev"] = rays["energy_eV"]
    validate(record, arrays)
    out.mkdir(parents=True, exist_ok=False)
    path = out / "column.npz"
    np.savez_compressed(path, **arrays)
    record["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (out / "column.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n", encoding="utf8")
    print(f"Entrance {len(live):,} · {record['passed_projector_pA']:.6f} pA", flush=True)
    return record, arrays


def validate(record, arrays):
    """Reconcile launch identities, currents, stop classes and display checkpoints."""
    if eels_vacuum.is_vacuum(record):
        eels_vacuum.verify(record, arrays)
    a = arrays
    ok = a["projector_stop"] == -1
    live = a["source_ids"]
    by_id = np.argsort(live)
    specimen = np.flatnonzero(ok)[np.argsort(a["specimen_ids"][ok])]
    if (
        len(a["specimen_ids"]) != record["sample"]
        or len(live) != record["passed_projector"]
        or np.unique(a["specimen_ids"]).size != len(a["specimen_ids"])
        or a["entrance"].shape != (len(live), 4)
        or not np.isfinite(a["energy_ev"]).all()
        or not np.all(a["energy_ev"] > 0.0)
        or not np.all(a["current_uA"] > 0.0)
        or not np.all(a["loss_ev"] >= 0.0)
        or len(live) + sum(record["blocked"].values()) != record["sample"]
        or not np.array_equal(live[by_id], a["specimen_ids"][specimen])
        or not np.array_equal(a["current_uA"][by_id], a["specimen_current_uA"][specimen])
        or not np.array_equal(a["loss_ev"][by_id], a["specimen_loss_ev"][specimen])
        or not np.array_equal(a["incident_ev"][by_id], a["specimen_incident_ev"][specimen])
        or not np.array_equal(a["energy_ev"], a["incident_ev"] - a["loss_ev"])
        or not np.isclose(a["current_uA"].sum() * 1.0e6, record["passed_projector_pA"], rtol=1.0e-11)
        or not np.isfinite(a["entrance"]).all()
        or not np.all(np.diff(a["z_mm"]) > 0)
    ):
        raise ValueError("EELS entry, current or identity mismatch")
    selected = a["groups"] == 4
    count = int(selected.sum())
    if (
        not np.array_equal(a["path_ids"][selected], live[:count])
        or not np.isfinite(a["xy_mm"][selected]).all()
        or not np.array_equal(a["xy_mm"][selected, -1] * [-1.0, 1.0], a["entrance"][:count, :2])
    ):
        raise ValueError("Incomplete support for the full EELS ray diagram")


def load_column(folder):
    """Read only fresh, current-settings selector input with matching launch weights."""
    folder = Path(folder)
    record = load_profile(folder / "column.json")
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    path = folder / "column.npz"
    if (
        record["schema"] != "normal-b-eels-column-v2"
        or record["sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()
        or not 0
        < record["passed_projector"]
        <= record["sample"]
        <= record["C2_transmitted"]
        <= record["gun_exit"]
        <= record["emitted"]
    ):
        raise ValueError("EELS upstream settings, source or archive changed")
    _check_mesh(record, profile)
    if _record_options(record).get("mg_feg") and "mg_relay" not in record:
        raise ValueError("Retrace this pre-match Murphy-Good column before acquiring a new exposure")
    with np.load(path, allow_pickle=False) as data:
        arrays = dict(data)
    verify_source(record, arrays, profile=profile)
    validate(record, arrays)
    spec = record["specimen"]
    relay = record["projector"]
    recipe = load_profile(project_root() / "configs/physics/eels_relay.json")
    cartridge = load_profile(project_root() / "configs/physics/normal_projector_cartridge.json")
    stage = next(row for row in cartridge["branches"] if (row["mode"], row["target"]) == ("imaging", 100000))
    expected = eels_relay.projector_zoom.setting(stage, 100000)
    insert = relay["image_corrector"]
    if not eels_vacuum.is_vacuum(record):
        si, low, core = eels_silicon.loss_lengths(spec["energy_ev"])
        if (
            spec["cif_sha256"] != hashlib.sha256(BUNDLED_SI_CIF.read_bytes()).hexdigest()
            or spec["plasmon_ev"] != si.plasmon_energy_ev
            or spec["threshold_ev"] != si.ionisation_energy_ev
            or not np.allclose([spec["plasmon_mfp_nm"], spec["ionisation_mfp_nm"]], [low, core], rtol=1.0e-12)
        ):
            raise ValueError("EELS silicon model mismatch")
    amps, _ = normal_default.launch_records(
        profile, emitted=record["emitted"], seed=record["illumination_seed"], **_record_options(record)
    )
    ids = arrays["specimen_ids"]
    if (
        not np.all((ids >= 0) & (ids < len(amps)))
        or not np.all(np.diff(ids) > 0)
        or not np.allclose(amps[ids], arrays["specimen_current_uA"], atol=0.0, rtol=1.0e-12)
        or not np.isclose(record["sample_pA"], amps[ids].sum() * 1.0e6, atol=0.0, rtol=1.0e-12)
        or not np.isclose(record["emitted_pA"], amps.sum() * 1.0e6, atol=0.0, rtol=1.0e-12)
        or spec["zero"] != int((arrays["specimen_loss_ev"] == 0).sum())
        or spec["lost_energy"] != record["sample"] - spec["zero"]
        or insert["currents_a"] != expected["insert_A"]
        or insert["cartridge_A"] != expected["cartridge_A"]
        or relay["currents_a"]["OL"] != cartridge["objective_A"]
        or abs(relay["magnification"] - recipe["magnification"]) > 0.01
        or abs(relay["b_mm"]) > 0.0001
        or record["reference_ev"] != recipe["reference_ev"]
        or relay["probe_reference_ev"] != record["reference_ev"]
        or any(relay["currents_a"][k] != v for k, v in recipe["drives_A"].items())
        or (relay["drift_mm"], relay["drift_radius_mm"]) != eels_relay.branch()
        or record["entrance_z_mm"] != arrays["z_mm"][-1]
        or record["sample_z_mm"] != profile["specimen_upper_surface_z_mm"]
    ):
        raise ValueError("EELS launch weights, specimen or relay mismatch")
    return record, arrays


def _check_mesh(record, profile):
    expected = illumination_mesh.verify_inputs(profile)
    lock = record.get("illumination_mesh", {})
    if (
        any(lock.get(k) != v for k, v in expected.items())
        or lock.get("field_sha256") != record["illumination_sha256"]
    ):
        raise ValueError("Incompatible Normal B illumination mesh or field")
    projector_mesh.verify_receipt(record["projector"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--beam", type=Path, help="Explicit fresh Normal B trace to continue")
    parser.add_argument("--emitted", type=int, choices=EMITTED_COUNTS, default=normal_default.COUNT)
    media = parser.add_mutually_exclusive_group()
    media.add_argument("--seed", default=91903, type=int, help="Si scattering random seed")
    media.add_argument("--vacuum", action="store_true", help="Empty object plane, no scattering")
    parser.add_argument("--mono", action="store_true", help="With --vacuum, fix energy at the object plane")
    add_source_flags(parser)
    parser.add_argument(
        "--source-seed", default=normal_default.SEED, type=int, help="Gun Sobol scramble seed"
    )
    args = parser.parse_args()
    if args.mono and not args.vacuum:
        parser.error("--mono requires --vacuum")
    if (args.cold_feg or args.mg_feg) and not args.vacuum:
        parser.error("Cold FEG sampling requires --vacuum")
    if args.output.exists():
        parser.error("Choose a new output directory")
    limit_worker()
    run_column(
        args.output, beam=args.beam, seed=args.seed, emitted=args.emitted, source_seed=args.source_seed,
        vacuum=args.vacuum, mono=args.mono, **source_options(cold_feg=args.cold_feg, mg_feg=args.mg_feg),
    )


def run_column(
    output, *, beam=None, seed=91903, emitted=normal_default.COUNT, source_seed=normal_default.SEED,
    vacuum=False, mono=False, cold_feg=False, mg_feg=False,
):
    """Run synchronously inside the GUI worker so cancellation stops the entire trace."""
    if mono and not vacuum:
        raise ValueError("Monoenergetic calibration requires vacuum")
    options = source_options(cold_feg=cold_feg, mg_feg=mg_feg)
    if options and not vacuum:
        raise ValueError("Cold FEG calibration requires vacuum")
    output = Path(output)
    if output.exists():
        raise ValueError("Choose a new EELS column directory")
    _sampling(emitted, source_seed, **options)
    if type(seed) is not int or not 0 <= seed < 2**31:
        raise ValueError("Expected a non-negative 31-bit scattering seed")
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    if beam is None:
        if __package__:
            from .illumination import run_dual_gap
        else:
            from illumination import run_dual_gap

        beam = output.with_name(output.name + "-illumination")
        run_dual_gap(beam, default_fem_profile(), count=emitted, seed=source_seed, **options)
    beam = Path(beam)
    normal_default.verify(beam, profile, dual_gap=True, emitted=emitted, seed=source_seed, **options)
    print("Solving Normal B projector fields and checking the EELS relay", flush=True)
    tracer, projector = eels_relay.calibrate(eels_relay.assembly(profile))
    continue_trace(output, beam, profile, tracer, projector, seed=seed, vacuum=vacuum, mono=mono, **options)


if __name__ == "__main__":
    main()
