"""Active Hard-Edge FEM Normal settings and checks on newly traced rays."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path

import numpy as np

from temsim.paths import project_root
from .profiles import APERTURE_ELECTRODES, default_fem_profile, load_profile, validate_objective_currents
from .relay import NORMAL_GEOMETRY, SCHEMA, reference, trial_currents

MODE = "nano_probe"
DESIGN = "normal_halo"
DUAL_GAP = "split_return"
CONDENSER_LENSES = ("C1", "C2", "C3", "Mini")
# The objective has a single series drive spanning illumination and projection.
B_ILLUMINATION_LENSES = (*CONDENSER_LENSES, "OL")
MG_RELAY = "normal-b-mg-relay-v1"
PROBE_TRIMS = {
    "probe_hp1_hexapole": "HP1", "probe_hp2_hexapole": "HP2",
    "probe_hpc_hexapole_x": "HPC X", "probe_hpc_hexapole_y": "HPC Y",
    "probe_hpol_hexapole_x": "HPOL X", "probe_hpol_hexapole_y": "HPOL Y",
    "qpolx": "QPOL X", "qpoly": "QPOL Y",
}
DUAL_PITCH_MM = .5
DUAL_GAP_HAADF_PIXELS = 768
MG_HAADF_PIXELS = 1152
COUNT = 100_000
SEED = 1249
APERTURE_UM = 100.
_FIXED = ("condenser_lens_1/physical-pack-0", "condenser_lens_2/physical-pack-1")
_AUXILIARY = ("ac/", "entrance", "diffraction_lens/", "intermediate_lens/", "projector_lens_")


def relay_path() -> Path:
    return project_root() / "configs/physics/fem_normal.json"


def settings():
    """Read all drives independently of any solved fields or previous run."""
    data = load_profile(relay_path())
    if (not isinstance(data, dict) or data.get("schema") != "fem-normal-settings-v1"
            or set(data) != {"schema", "current_A", *APERTURE_ELECTRODES}
            or [data[k] for k in APERTURE_ELECTRODES] != [1000., APERTURE_UM, 4000.]):
        raise ValueError("Invalid Normal settings or aperture geometry")
    drives = data["current_A"]
    if (not isinstance(drives, dict) or len(drives) != 30
            or any(type(v) not in (int, float) or not math.isfinite(v)
                   or (k.startswith(("ac/", "entrance")) and v) for k, v in drives.items())):
        raise ValueError("Normal needs all 30 finite winding currents and zero scan")
    validate_objective_currents(drives)
    return data


def rebuild_manifest():
    return project_root() / "configs/physics/fem_rebuild_inputs.json"


def aperture_request(config):
    """Derive physical foil limits from the liner geometry, without a solved electrode file."""
    seed = load_profile(project_root() / "configs/physics/gun_electrode_seed.json")["request"]
    rings = []
    for (key, electrode), z in zip(APERTURE_ELECTRODES.items(), (.445, .765, 1.010), strict=True):
        wall, = (w for w in seed["grounded_liner"] if w["start_m"] <= z <= w["stop_m"])
        rings.append(dict(key=electrode, inner_m=config[key] / 2e6, outer_m=wall["inner_m"]))
    return dict(rings=rings)


def load_relay(profile, path):
    """Only the installed config is bound at run time. Imported trials retain their own identity."""
    if Path(path).resolve() != relay_path().resolve():
        return load_profile(path)
    return _configured_trial(profile, settings())


def _configured_trial(profile, data):
    drives = data["current_A"]
    if (drives.keys() != profile["current_A"].keys()
            or any(drives[k] != profile["current_A"][k] for k in drives
                   if k in _FIXED or k.startswith(_AUXILIARY))
            or any(data[k] != profile[k] for k in APERTURE_ELECTRODES)):
        raise ValueError("The configured winding layout or fixed inputs differ from the FEM basis. Rebuild fields.")
    return dict(schema=SCHEMA, normal_geometry=NORMAL_GEOMETRY, reference=reference(profile),
                current_A={k: v for k, v in drives.items() if k not in _FIXED and not k.startswith(_AUXILIARY)})


def haadf_pixels(report, requested=None):
    """At fixed pitch the wider B grid retains the outer specimen arrivals."""
    if requested is not None:
        return requested
    plan = report.get("illumination") or {}
    if plan.get("geometry") != DUAL_GAP:
        return 512
    from temsim.physics.mg_emission import METHOD
    sampling = report.get("source_sampling")
    if isinstance(sampling, dict) and sampling.get("method") == METHOD:
        return MG_HAADF_PIXELS
    return DUAL_GAP_HAADF_PIXELS


def check_scan_source(illumination, folder, meta):
    """Require the scan to use the same arrivals even when C3 data are stored separately."""
    report = load_profile(illumination / "result.json")
    beam = illumination / "landings.npz"
    scan = folder / "landings.npz"
    if (meta["field_sha256"] != report["field_sha256"] or meta["source_sampling"] != report["source_sampling"]
            or meta["arrivals"] != report["sample"] or meta["emitted"] != report["emitted"]
            or not np.isclose(meta["sample_pA"], report["sample_nA"]*1000, rtol=1.e-10, atol=0)
            or report["landings_sha256"] != hashlib.sha256(beam.read_bytes()).hexdigest()
            or meta["landings_sha256"] != hashlib.sha256(scan.read_bytes()).hexdigest()):
        raise ValueError("The illumination and detector scan use different source records")
    if report["landings_sha256"] != meta["landings_sha256"]:
        with np.load(beam, allow_pickle=False) as expected, np.load(scan, allow_pickle=False) as actual:
            for key in ("ray_ids", "parent_ids", "current_uA", "end", "energy_eV", "axial_field_T"):
                if not np.array_equal(expected[key], actual[key]):
                    raise ValueError(f"HAADF specimen data differ at {key}")


def is_reference_profile(path) -> bool:
    """Never apply the installed relay implicitly to a user-built instrument."""
    return path is not None and Path(path).resolve() == default_fem_profile().resolve()


def options(count=COUNT, seed=SEED) -> list[str]:
    """Explicitly replay the original, shared-gap Normal operating point."""
    return ["--mode", MODE, "--count", str(count), "--seed", str(seed),
            "--aperture-um", str(APERTURE_UM), "--relay", str(relay_path()), "--tecnai"]


def dual_gap_options(count=COUNT, seed=SEED) -> list[str]:
    """Use the same launches with the dual-gap insert and its own Normal relay."""
    return ["--mode", MODE, "--count", str(count), "--seed", str(seed),
            "--aperture-um", str(APERTURE_UM), "--relay", str(relay_path()), "--split-return"]


def configured_currents(profile):
    data = settings()
    trial = _configured_trial(profile, data)
    return trial_currents(profile, trial) | {k: data["current_A"][k] for k in _FIXED}


def dual_gap_drives(profile, path=None, *, complete=False):
    """Resolve all 18 illumination windings for the B insert on the installed FEM basis."""
    from .illumination import set_lenses
    from .split_condenser import dual_gap_configuration

    pair, overrides = dual_gap_configuration(path)
    currents = configured_currents(profile)
    allowed = currents.keys() - set(_FIXED)
    if not overrides.keys() <= allowed:
        raise ValueError(f"Invalid dual-gap relay windings: {sorted(overrides.keys() - allowed)}")
    if complete and overrides.keys() != allowed:
        raise ValueError("Provide the complete matched Normal B relay and corrector windings")
    # Even when the new value equals a default, a series circuit must be specified as a unit.
    objective = {key for key in allowed if key.startswith("objective_lens/")}
    if overrides.keys() & objective and not objective <= overrides.keys():
        raise ValueError("Provide both series windings of the objective lens in the B relay")
    validate_objective_currents(overrides)
    return set_lenses(currents | overrides, pair)


def dual_gap_settings(profile, path=None):
    """Include the fixed scan and projector windings for full instrument readout."""
    return dict(schema="fem-dual-gap-settings-v1", current_A=profile["current_A"] | dual_gap_drives(profile, path),
                **{key: profile[key] for key in APERTURE_ELECTRODES})


def mg_relay(profile):
    """Resolve the matched Normal B windings only for the regulated emitter."""
    from .illumination import read_lenses

    root = project_root() / "configs/physics"
    drives = dual_gap_drives(profile, root / "mg_normal.json", complete=True)
    if read_lenses(drives)["OL"] != load_profile(root / "normal_projector_cartridge.json")["objective_A"]:
        raise ValueError("The regulated Normal B relay requires the installed EELS objective current")
    return dict(schema=MG_RELAY, current_A=drives)


def _check_insert(spec):
    """Reject a missing return, wrong mesh or incomplete pair of unit responses."""
    if (not isinstance(spec, dict)
            or spec.get("schema") != "split-condenser-v2"
            or spec.get("return_plate") is not True or spec.get("pitch_mm") != DUAL_PITCH_MM
            or not isinstance(spec.get("section_local_zr_mm"), dict)
            or "midplate" not in spec["section_local_zr_mm"]
            or not isinstance(spec.get("basis_sha256"), list) or len(spec["basis_sha256"]) != 2
            or not all(isinstance(h, str) and len(h) == 64 for h in spec["basis_sha256"])
            or spec["basis_sha256"][0] == spec["basis_sha256"][1]):
        raise ValueError("Dual-gap Normal requires both FEM unit fields and the central magnetic return")


def check_dual_gap(plan):
    if plan.get("geometry") != DUAL_GAP:
        raise ValueError("Dual-gap Normal requires the calibrated split-return geometry")
    _check_insert(plan.get("split"))


def matches_relay(report, profile):
    """Recognize a fixed Normal drive set independently of the output path and seed."""
    plan = report.get("illumination", {})
    if (plan.get("mode") != MODE or plan.get("geometry") not in ("installed", DUAL_GAP)
            or plan.get("foil_diameter_um") != APERTURE_UM or plan.get("round_only")
            or plan.get("reference") != reference(profile)):
        return False
    try:
        from temsim.physics.mg_emission import METHOD as regulated

        sampling = report.get("source_sampling", {})
        if not isinstance(sampling, dict):
            return False
        if sampling.get("method") == regulated:
            check_dual_gap(plan)
            return plan.get("relay_id") == MG_RELAY and plan.get("current_A") == mg_relay(profile)["current_A"]
        if "relay_id" in plan:
            return False
        if plan["geometry"] == DUAL_GAP:
            check_dual_gap(plan)
            return plan.get("current_A") == dual_gap_drives(profile)
        return plan.get("split") is None and plan.get("current_A") == configured_currents(profile)
    except (KeyError, OSError, ValueError):
        # An explicitly selected alternative may have different hardware or no Normal settings.
        return False


def _matches_tem_hardware(report, profile, *, adjusted=False):
    """Validate the Microprobe winding map separately from collimation."""
    from .illumination import LENSES, read_lenses

    plan = report.get("illumination") or {}
    if (plan.get("tem_b") is not True or plan.get("mode") != "micro_probe"
            or plan.get("geometry") != "split" or plan.get("round_only") is not True
            or plan.get("foil_diameter_um") != APERTURE_UM or plan.get("focus_calibration") is not None
            or not plan.get("field_sha256") or plan["field_sha256"] != report.get("field_sha256")):
        return False
    try:
        _check_insert(plan.get("split"))
        currents = plan["current_A"]
        normal = dual_gap_drives(profile)
        # Manual TEM starts from the same collimation, then applies explicit
        # independent edits. An OL change must appear in the overrides below.
        base = plan["condenser_base_A"] if adjusted else plan["lenses_A"]
        return (plan["reference"] == reference(profile)
                and set(currents) == set(normal)
                and all(math.isfinite(v) and (not v or k.partition("/")[0] in LENSES.values())
                        for k, v in currents.items())
                and read_lenses(currents) == plan["lenses_A"]
                and base["OL"] == read_lenses(normal)["OL"]
                and math.isfinite(plan["pencil"]["edge_mrad"])
                and 0. <= plan["pencil"]["edge_mrad"])
    except (KeyError, OSError, TypeError, ValueError):
        return False


def matches_tem_b(report, profile):
    """Only the original collimated Microprobe qualifies as the automatic preset."""
    plan = report.get("illumination") or {}
    return ("condenser_overrides_A" not in plan and _matches_tem_hardware(report, profile)
            and plan["pencil"]["edge_mrad"] < .001)


def matches_adjusted_tem_b(report, profile):
    """Accept explicit trims with a verified starting objective and a single series OL current."""
    from .illumination import set_lenses

    if not _matches_tem_hardware(report, profile, adjusted=True):
        return False
    plan = report["illumination"]
    overrides = plan.get("condenser_overrides_A")
    base = plan.get("condenser_base_A")
    return (isinstance(overrides, dict) and bool(overrides) and overrides.keys() <= set(B_ILLUMINATION_LENSES)
            and isinstance(base, dict) and base.keys() == plan["lenses_A"].keys()
            and all(type(v) in (int, float) and math.isfinite(v) for v in (*base.values(), *overrides.values()))
            and base | overrides == plan["lenses_A"]
            and set_lenses(plan["current_A"], plan["lenses_A"]) == plan["current_A"])


def matches_b_projector(report, profile):
    """Only the projector and fixed objective are common to these two illuminations."""
    return (((report.get("illumination") or {}).get("geometry") == DUAL_GAP
             and matches_relay(report, profile)) or matches_tem_b(report, profile))


def launch_records(profile, *, emitted=COUNT, seed=SEED, cold_feg=False, mg_feg=False):
    """Recreate source IDs and absolute ray weights without loading a previous transport."""
    from temsim.physics.fem_source_sampling import angular_budgets, angular_quadrature
    from .profiles import input_file, paired_tip_population

    if cold_feg or mg_feg:
        if cold_feg and mg_feg:
            raise ValueError("Select only one emission law")
        if mg_feg:
            from temsim.physics.mg_emission import replay
        else:
            from temsim.physics.cold_feg_sampling import replay
        _, amps, pairs, _ = replay(profile, emitted, seed)
        return amps, pairs

    cap = load_profile(input_file(profile, "electrodes"))["request"]["cathode_geometry"]
    source = load_profile(input_file(profile, "source_profile"))
    with np.load(input_file(profile, "original_source"), allow_pickle=False) as archive:
        phase, current, digest = paired_tip_population(
            archive["phase"], archive["weight_uA"], sampling=source.get("source_sampling"))
    if digest != profile["source_phase_current_sha256"] or len(current) != profile["source_count"]:
        raise ValueError("Normal emission does not match the installed source")
    weights, parents = [], []
    for i, n in enumerate(angular_budgets(emitted)):
        _, amps, pairs, _ = angular_quadrature(phase, current, cap["apex_radius_nm"], n, seed+i)
        weights.append(amps * (n / emitted))
        parents.append(pairs)
    return np.concatenate(weights), np.concatenate(parents)


def verify(directory, profile, *, dual_gap=False, emitted=COUNT, seed=SEED, cold_feg=False, mg_feg=False):
    """Validate one trace against its own source, field, trajectories and measurements."""
    from temsim.physics.fem_source_sampling import angular_budgets, landing_metrics
    from .illumination import read_lenses
    from .probe_screen import verify_screen
    from .ray_paths import load_illumination_paths, representative_indices

    directory = Path(directory)
    plan = load_profile(directory / "proposal.json")
    report = load_profile(directory / "result.json")
    if dual_gap is None:  # Derived measurements follow their verified parent illumination.
        dual_gap = plan.get("geometry") == DUAL_GAP
    if dual_gap:
        check_dual_gap(plan)
    if mg_feg:
        if not dual_gap or plan.get("relay_id") != MG_RELAY:
            raise ValueError("Murphy-Good emission requires its matched Normal B relay")
        currents = mg_relay(profile)["current_A"]
    else:
        if "relay_id" in plan:
            raise ValueError("Unexpected matched relay for another gun law")
        currents = dual_gap_drives(profile) if dual_gap else configured_currents(profile)
    expected = dict(schema="fem-illumination-v1", mode=MODE, geometry=DUAL_GAP if dual_gap else "installed",
                    reference=reference(profile), count=emitted, seed=seed, foil_diameter_um=APERTURE_UM,
                    current_A=currents, lenses_A=read_lenses(currents), round_only=False,
                    focus_calibration=None)
    if not dual_gap:
        expected["split"] = None
    if (any(plan.get(key) != value for key, value in expected.items())
            or report.get("illumination") != plan or not plan.get("field_sha256")
            or report.get("field_sha256") != plan["field_sha256"]):
        raise ValueError("Default Normal trace does not match the installed relay or field")
    sampling = dict(method="angular_quadrature", runs=[
        dict(emitted=size, seed=seed+i) for i, size in enumerate(angular_budgets(emitted))
    ])
    if cold_feg or mg_feg:
        from temsim.physics import cold_feg_sampling, mg_emission
        if cold_feg and mg_feg:
            raise ValueError("Select only one emission law")
        model = mg_emission if mg_feg else cold_feg_sampling
        sampling = model.sampling(emitted, seed)
    pair_count = (emitted if cold_feg or mg_feg else profile["source_count"])//2
    if (report.get("emitted") != emitted or report.get("source_sampling") != sampling
            or report.get("source_sha256") != profile["source_phase_current_sha256"]
            or report.get("solution_sha256") != profile["solution_sha256"]
            or report.get("electrode_request_sha256") != profile["electrode_request_sha256"]
            or not np.isclose(report["emitted_nA"], profile["source_current_uA"] * 1000, rtol=1e-12)):
        raise ValueError("Wrong Normal emission, angular sampling or source current")
    path = directory / "landings.npz"
    if hashlib.sha256(path.read_bytes()).hexdigest() != report.get("landings_sha256"):
        raise ValueError("Default Normal landing file does not match the trace")
    with np.load(path, allow_pickle=False) as data:
        ids, weights, parents = data["ray_ids"], data["current_uA"], data["parent_ids"]
        end, energy = data["end"], data["energy_eV"]
        n = report["sample"]
        if (not 0 < n <= report["C2_transmitted"] <= report["gun_exit"] <= emitted
                or ids.dtype.kind not in "iu" or ids.shape != (n,) or np.any(ids[1:] <= ids[:-1])
                or np.any((ids < 0) | (ids >= emitted))
                or parents.dtype.kind not in "iu" or parents.shape != (n,)
                or np.any((parents < 0) | (parents >= pair_count))
                or end.shape != (n, 4) or not np.isfinite(end).all()
                or weights.shape != (n,) or not np.isfinite(weights).all() or not (weights > 0).all()
                or not np.isclose(weights.sum() * 1000, report["sample_nA"], atol=0, rtol=1e-12)
                or not np.isclose(weights.sum() * 1e6, report["geometric_probe"]["sample_pA"],
                                  atol=0, rtol=1e-12)):
            raise ValueError("Invalid Normal specimen arrivals or absolute current")
        if cold_feg or mg_feg:
            _, launch_uA, pairs, offset = model.replay(profile, emitted, seed)
            if (energy.shape != ids.shape
                    or not np.allclose(energy - cold_feg_sampling.gun_gain_ev(), offset[ids],
                                       atol=1.e-5, rtol=0.)):
                raise ValueError("Cold FEG object-plane energies do not match their emitted IDs")
        else:
            launch_uA, pairs = launch_records(profile, emitted=emitted, seed=seed)
        if (not np.array_equal(parents, pairs[ids])
                or not np.allclose(weights, launch_uA[ids], rtol=1e-12, atol=0)
                or not np.isclose(launch_uA.sum() * 1000, report["emitted_nA"], rtol=1e-12, atol=0)):
            raise ValueError("Normal source parents or current_uA differ from the emitted rays")
        entrance = data.get("entrance")
        if (entrance is None or entrance.shape != (n, 4) or not np.isfinite(entrance).all()
                or float(data.get("entrance_z_m", 0.)) != .860 or energy.shape != (n,)
                or not np.isfinite(energy).all() or np.any(energy <= 0)):
            raise ValueError("Incomplete Normal pupil or energy data")
        measured = landing_metrics(end, weights, parents, project_focus=False)
        for key in ("d50_nm", "d95_nm", "rms_radius_nm", "alpha95_mrad"):
            if not np.isclose(measured[key], report["geometric_probe"][key], rtol=1e-10, atol=1e-12):
                raise ValueError(f"Normal geometric measurement differs at {key}")
    # A repeatable beam may still miss the independent Si resolution targets.
    if not verify_screen(report, MODE):
        raise ValueError("The illumination measurement does not match these arrivals")
    paths = load_illumination_paths(directory, report)
    reached = paths.source_ids[paths.groups == 3]
    if (not len(reached) or paths.source_ids.max() >= emitted or not np.isin(reached, ids).all()):
        raise ValueError("Default Normal display paths belong to a different trace")
    if "gun_beam" in report:
        selected = representative_indices(np.arange(n), 64)
        if (not np.array_equal(reached, ids[selected])
                or not np.allclose(paths.xy_mm[paths.groups == 3, -1], end[selected, :2]*1000.,
                                   rtol=1.e-6, atol=1.e-11)):
            raise ValueError("Tip trajectories do not reach the measured Normal specimen arrivals")
    column = report["relative_crossovers"]
    if report["gun_crossovers"]["status"] != "PASS":
        raise ValueError("Default Normal gun crossover check failed")
    # Both calibrated Normal presets require four post-gun crossovers.
    if (column["status"] != "PASS"
            or sum(len(row["waist_z_mm"]) for row in column["intervals"].values()) != 4):
        raise ValueError("Default Normal crossover check failed")
    return report
