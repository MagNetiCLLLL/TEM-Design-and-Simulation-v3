"""Run a saved, zero-scan material-field working point from its physical tip."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.paths import bundled_root, project_root

TIP_PAIR_SCHEMA = "fei-tip-diametric-equal-pairs-v1"

FEM_ILLUMINATION_LABELS = {
    "nano_probe": "Nanoprobe Normal",
    "nano_probe_large_angle": "Nanoprobe (Large angle)",
    "micro_probe": "Microprobe",
}
FEM_BEAM_CONDITION_LABELS = {"parallel": "Parallel", "focused": "Focused"}

APERTURE_ELECTRODES = {
    "c1_aperture_um": "C1_aperture",
    "c2_aperture_um": "condenser_aperture_2",
    "c3_aperture_um": "condenser_aperture_3",
}


def fem_illumination_mode(record, *related):
    """Resolve a native mode and reject mismatched trace or excitation records.

    The original Nanoprobe and C1 control archives predate the machine-readable
    field. Their display label in excitation.json is not a mode identifier.
    """
    if not isinstance(record, dict):
        raise ValueError("Expected a FEM record containing illumination_mode.")
    mode = record.get("illumination_mode", "nano_probe")
    if not isinstance(mode, str) or mode not in FEM_ILLUMINATION_LABELS:
        raise ValueError(f"Invalid FEM illumination_mode: {mode!r}")
    if any(fem_illumination_mode(item) != mode for item in related):
        raise ValueError("The FEM working point, excitation and trace must agree on illumination_mode.")
    return mode


def fem_beam_condition(record, *related):
    """Read the requested beam condition independently of probe type.

    Legacy defaults name the intended illumination, never a measured result.
    """
    default = "parallel" if fem_illumination_mode(record) == "micro_probe" else "focused"
    condition = record.get("beam_condition", default)
    if not isinstance(condition, str) or condition not in FEM_BEAM_CONDITION_LABELS:
        raise ValueError(f"Invalid FEM beam_condition: {condition!r}")
    if any(fem_beam_condition(item) != condition for item in related):
        raise ValueError("The FEM working point, excitation and trace must agree on beam_condition.")
    return condition


def validate_objective_currents(currents):
    """The upper and lower packs of the objective share one series supply."""
    series = {amps for name, amps in currents.items() if name.startswith("objective_lens/")}
    if len(series) > 1:
        raise ValueError("Use the same signed current for both series windings of the objective lens.")


def fem_gun_lens_voltage_kv(settings=None, excitation=None):
    """FEM gun-lens voltage (kV from the tip): rebuild setting, else the run's excitation, else the FEM default."""
    import math
    import tomllib

    for source in (settings or {}, excitation or {}):
        if "gun_lens_voltage_kv" in source:
            value = source["gun_lens_voltage_kv"]
            break
    else:
        with (project_root() / "configs/physics/nanoprobe_total_field.toml").open("rb") as stream:
            value = tomllib.load(stream)["excitation"]["gun_lens_voltage_kv"]
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError("The FEM gun-lens voltage must be a finite, non-negative number of kV.")
    return float(value)


def fem_aperture_openings(request, settings=None):
    """Return foil diameters in µm, applying edits within the installed apertures."""
    from temsim.module_manifest import part_data

    rings = {row["key"]: row for row in request["rings"]}
    settings = settings or {}
    openings = {}
    for key, electrode in APERTURE_ELECTRODES.items():
        ring = rings[electrode]
        value = settings.get(key, 2e6 * ring["inner_m"])
        if key in settings:
            if key == "c1_aperture_um":
                from temsim.optics.electron_gun import FieldEmissionGun
                radius_mm = FieldEmissionGun().c1_aperture.maximum_radius_mm
            else:
                column = project_root() / "configs/instruments/column/C3_ProbeCorrector.toml"
                radius_mm = part_data(column, electrode)["maximum_radius_mm"]
            maximum = min(radius_mm * 2000, ring["outer_m"] * 2e6)
            if (isinstance(value, bool) or not isinstance(value, (float, int)) or
                    not np.isfinite(value) or not 0 < value <= maximum):
                raise ValueError(f"{electrode}: enter a finite open diameter within (0, {maximum:g}] µm.")
        openings[key] = value
    return openings

CURRENT_FIELD_STATUS = "Install the current FEM field inputs before tracing new rays in the optics terminal."


def current_total_profile():
    """Installed field inputs for the standard Nanoprobe."""
    return project_root() / "configs/operating_modes/hard_edge_fem/nanoprobe/working-point.json"


def default_fem_profile():
    """A missing field installation must not select an older working point."""
    return current_total_profile()


def default_c1_fem_profile():
    """Use only the installed C1 aperture-control fields."""
    return current_total_profile().parent.parent / "c1-aperture-control/working-point.json"


def linked_fem_definitions(files):
    """Return portable asset names for files referenced by the installed modules."""
    from temsim.shared_tip import dependencies

    configs = project_root() / "configs"
    return {"linked/" + path.relative_to(configs).as_posix(): path
            for key in ("gun_manifest", "column_manifest", "recording_manifest")
            for path in dependencies(files[key])}


def _validate_linked_definitions(profile, files):
    """Guard against changes to geometry stored outside the three module files."""
    linked = {name for name in profile["assets"] if name.startswith("linked/")}
    if linked:
        expected = linked_fem_definitions(files)
        if linked != expected.keys():
            raise ValueError("The linked instrument file list differs from the checkpoint")
        for name, path in expected.items():
            if input_file(profile, name).resolve() != path:
                raise ValueError(f"Different linked instrument file: {name}")
        return

    # The original Normal and C1 archives predate linked-file receipts. Their
    # resolved tip and stage parts are fixed by the native model input hashes.
    from temsim.module_manifest import read_document

    root = project_root()
    expected = load_profile(root / "configs/physics/nanoprobe_fixed_inputs.json")["fixed_input_sha256"]
    for asset, keys in (("gun_manifest", ("feg_tip",)), ("column_manifest", ("sample_stage", "sample_holder"))):
        path = files[asset]
        module = path.relative_to(root / "configs/instruments").as_posix()
        parts = {part["key"]: part for part in read_document(path)["parts"]}
        for key in keys:
            fixed = {k: v for k, v in parts[key].items() if k != "parameter_metadata"}
            raw = json.dumps(fixed, sort_keys=True, allow_nan=False, separators=(",", ":")).encode()
            if hashlib.sha256(raw).hexdigest() != expected[f"{module}/{key}"]:
                raise ValueError(f"Linked instrument definition changed: {key}")


def validate_population_receipt(profile, result, *, replay=False):
    """Check seed provenance separately from the population that actually flew.

    A replay can deliberately resample the archive. In that case regenerate
    the declared launches before trusting a different trajectory identity.
    """
    from temsim.fem.population import launch_population, validate_population
    from temsim.fem.probe_screen import validate_targets

    actual = result.get("source_phase_current_sha256")
    stored = profile["source_phase_current_sha256"]
    if (result.get("source_sampling") != TIP_PAIR_SCHEMA or not isinstance(actual, str) or len(actual) != 64
            or result.get("emitted") != profile["source_count"]
            or result.get("seed_archive_sha256") != profile["assets"]["original_source"]["sha256"]):
        raise ValueError("The FEM trace and original paired tip archive differ")
    if "population" not in result:
        if actual != stored or "population" in profile or "seed_source_sha256" in result:
            raise ValueError("Missing or incompatible FEM sampling recipe")
        return
    mode = fem_illumination_mode(profile, result)
    condition = fem_beam_condition(profile, result)
    plan = validate_population(mode, profile["source_count"], result["population"])
    seed_sha = profile.get("seed_source_sha256", stored)
    if result.get("seed_source_sha256") != seed_sha:
        raise ValueError("The FEM emission came from a different paired seed archive")
    validate_targets(condition, result.get("targets"))
    if plan == profile.get("population"):
        if actual != stored:
            raise ValueError("The saved sampling recipe produced a different FEM emission")
    elif replay:
        with np.load(input_file(profile, "original_source"), allow_pickle=False) as archive:
            phase, weights, digest = paired_tip_population(
                archive["phase"], archive["weight_uA"], sampling=str(archive.get("source_sampling", "")))
        radius = load_profile(input_file(profile, "electrodes"))["request"]["cathode_geometry"]["apex_radius_nm"]
        phase, weights, _ = launch_population(phase, weights, radius, plan)
        if digest != seed_sha or paired_tip_population(phase, weights, sampling=TIP_PAIR_SCHEMA)[2] != actual:
            raise ValueError("The replay does not match the declared angular seed or currents")
    else:
        raise ValueError("The FEM sampling recipe differs from the working point")


def _validate_physical_receipts(profile, excitation, result):
    """Check the solved inputs, then the matching trace when one is requested."""
    electrodes = load_profile(input_file(profile, "electrodes"))
    request = electrodes["request"]
    geometry = load_profile(input_file(profile, "geometry_recipe"))
    drives = profile["current_A"]
    if (not isinstance(drives, dict) or not drives or drives != excitation["static_currents_A"]
            or drives != geometry["current_A"] or any(
                type(v) not in (int, float) or not np.isfinite(v) for v in drives.values())):
        raise ValueError("Winding currents differ from the solved excitation")
    if profile["electrode_request_sha256"] != electrodes["request_sha256"]:
        raise ValueError("The electrode request differs from the solved excitation")
    count = profile["source_count"]
    if type(count) is not int or count <= 0 or count != excitation["source_count"]:
        raise ValueError("The source count differs from the excitation")
    if profile["electrostatic"]["high_tension_kV"] != request["high_tension_v"] / 1000.:
        raise ValueError("The high tension differs from the electrode solve")
    for key, diameter in fem_aperture_openings(request).items():
        if not np.isclose(profile[key], diameter, rtol=0., atol=1.e-8):
            raise ValueError(f"The {key} opening differs from the electrode solve")
    if result is None:
        return
    if any("population" in row or "seed_source_sha256" in row for row in (profile, excitation, result)):
        if (profile.get("population") != excitation.get("population")
                or profile.get("targets", {}) != excitation.get("targets", {})
                or profile.get("targets", {}) != result.get("targets", {})):
            raise ValueError("Sampling or illumination limits differ from the saved excitation")
        validate_population_receipt(profile, result)
    if (profile["solution_sha256"] != result["field_sha256"]
            or profile["electrode_request_sha256"] != result["electrode_request_sha256"]):
        raise ValueError("The electrode or magnetic field identity differs from the trace")
    if (count != result["emitted"]
            or profile["source_phase_current_sha256"] != result["source_phase_current_sha256"]
            or profile["source_current_uA"] != result["emitted_nA"] / 1000.):
        raise ValueError("The paired source differs from the completed trace")
    if profile["specimen_upper_surface_z_mm"] != result["sample_z_mm"]:
        raise ValueError("The specimen plane differs from the completed trace")


def validate_fem_fields(profile):
    """Accept an explicitly field-only installation or a fully verified new trace."""
    inputs_only = profile.get("inputs_only") is True and "result" not in profile["assets"]
    return validate_active_fem_profile(profile, inputs_only=inputs_only)


def validate_active_fem_profile(profile, *, inputs_only=False):
    """Validate installed field inputs. Fresh jobs have no particle result until transport finishes."""
    if not inputs_only and profile.get("inputs_only") is True and "result" not in profile["assets"]:
        raise ValueError("This installation contains FEM fields only. Use mode fem, run and wait in the optics terminal.")
    try:
        files = {key: input_file(profile, key) for key in
                 ("gun_manifest", "column_manifest", "recording_manifest", "starting_refinement")}
        tables = load_profile(input_file(profile, "table_receipt"))
        edge = tables.get("hard_edge_lens") or {}
        if tables["solution_sha256"] != profile["solution_sha256"]:
            raise ValueError("the field table belongs to a different solution")
        if edge.get("decomposition") != "linear-winding-superposition-v1" or "winding_basis" not in profile["assets"]:
            raise ValueError("the field has no per-winding hard-edge decomposition")
        if edge.get("basis_sha256") != profile["assets"]["winding_basis"]["sha256"]:
            raise ValueError("the winding table belongs to a different solution")
        if edge.get("windowing") != "divergence-free-vector-potential-v1":
            raise ValueError("the field predates divergence-free edge windowing")
        for key in ("gun_table", "column_table"):
            if tables[key + "_sha256"] != profile["assets"][key]["sha256"]:
                raise ValueError(f"the {key} differs from the magnetic receipt")
        if profile.get("format") == "nanoprobe-total-field-v1":
            excitation = load_profile(input_file(profile, "excitation"))
            result = None if inputs_only else load_profile(input_file(profile, "result"))
            related = (excitation,) if inputs_only else (excitation, result)
            fem_illumination_mode(profile, *related)
            fem_beam_condition(profile, *related)
            _validate_physical_receipts(profile, excitation, result)
        _validate_linked_definitions(profile, files)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise ValueError(f"Rebuild FEM fields for the current instrument ({exc}).") from exc
    return tables


def load_profile(path):
    """Load the explicitly selected archive; never substitute a startup preset."""
    return json.loads(Path(path).read_text(encoding="utf-8"))


def input_file(profile, name):
    entry = profile["assets"][name]
    path = project_root() / entry["path"]
    with path.open("rb") as stream:
        digest = (hashlib.sha256(stream.read().replace(b"\r\n", b"\n"))
                  if entry.get("normalize_lf") else hashlib.file_digest(stream, "sha256"))
        if digest.hexdigest() != entry["sha256"]:
            raise ValueError(f"Field checkpoint checksum mismatch: {path.name}")
    return path


def validate_gun_handoff(profile, editor_exit_mm=None):
    """Match the solved electric, magnetic and active instrument coordinates."""
    from math import isclose

    electrodes = load_profile(input_file(profile, "electrodes"))["request"]
    solved = float(electrodes["domain"]["gun_exit_m"]) * 1000
    recipe = load_profile(input_file(profile, "geometry_recipe"))["recipe"]
    for recorded in (recipe.get("gun_exit_from_tip_mm", 450.0), profile.get("gun_exit_z_mm", solved)):
        if not isclose(solved, float(recorded), rel_tol=0, abs_tol=1e-8):
            raise ValueError("The electric and magnetic fields use different gun exit positions")
    if editor_exit_mm is not None and not isclose(solved, editor_exit_mm, rel_tol=0, abs_tol=1e-8):
        raise ValueError(f"The edited gun exits at {editor_exit_mm:g} mm. The saved FEM fields use "
                         f"{solved:g} mm. Rebuild the fields for the edited instrument to retrace it.")
    return solved


def paired_tip_population(phase, weights, *, sampling=None):
    """Interleave each fixed-CDF seed and its opposite about the local gun axis.

    The FEI archive repeats a complete angular-weight cycle in each half. Its
    prefix supplies one original emitter per pair, preserving the charge per
    stratum at the requested count. XYZ and momentum are in the tip frame.
    """
    phase = np.asarray(phase, dtype="<f8")
    weights = np.asarray(weights, dtype="<f8")
    count = len(phase)
    half = count // 2
    if (count < 2 or count % 2 or phase.shape != (count, 6)
            or weights.shape != (count,) or not np.isfinite(phase).all()
            or not np.isfinite(weights).all() or np.any(weights <= 0)):
        raise ValueError("Invalid particles or weights for the diametric source strata")
    rotation = np.array([-1., -1., 1., -1., -1., 1.])
    paired = (np.array_equal(phase[1::2], phase[::2] * rotation)
              and np.array_equal(weights[::2], weights[1::2]))
    if sampling == TIP_PAIR_SCHEMA and not paired:
        raise ValueError("The archive declares diametric emission but its phase or pair weights differ")
    if paired:
        launch = np.ascontiguousarray(phase)
        current = np.ascontiguousarray(weights)
    else:
        if not np.array_equal(weights[:half], weights[half:]):
            raise ValueError("A diametric FEI source requires two complete, equally weighted strata sequences")
        launch = np.empty_like(phase, order="C")
        launch[::2] = phase[:half]
        launch[1::2] = phase[:half] * rotation
        current = np.repeat(weights[:half], 2)
    digest = hashlib.sha256(launch.tobytes())
    digest.update(current.tobytes())
    return launch, current, digest.hexdigest()


def gun_sample_z_m(gun_exit_m):
    """Gun table from 2 mm before the tip to at least 2 mm beyond its exit."""
    if not np.isfinite(gun_exit_m) or gun_exit_m <= 0:
        raise ValueError("Invalid magnetic gun exit")
    intervals = int(np.ceil((gun_exit_m + .004) / .0005 - 1e-12))
    return np.arange(intervals + 1) * .0005 - .002


def gun_polar_input(gun):
    """Prepare a gun table for tracking, retaining any nonuniform radial knots."""
    field = gun["polar_field_T"]
    z = np.asarray(gun["z_m"])
    radii = np.asarray(gun["radii_m"], dtype=np.float64)
    expected_z = gun_sample_z_m(float(gun.get("gun_exit_m", .45)))
    if (field.ndim != 4 or field.shape[-1] != 3 or field.shape[0] != len(expected_z)
            or min(field.shape[1:3]) < 4 or not np.isfinite(field).all()
            or z.shape != expected_z.shape
            or not np.allclose(z, expected_z, atol=1e-14, rtol=0)
            or radii.shape != (field.shape[1],) or not np.isfinite(radii).all()
            or radii[0] != 0.0 or abs(radii[-1] - .012) > 1e-14
            or np.any(np.diff(radii) <= 0.0)
            or not np.allclose(field[:, 0], field[:, 0, :1], atol=1e-15, rtol=0)):
        raise ValueError("Invalid total-field gun bore table")
    field = np.ascontiguousarray(field)
    # Uniform archives keep their original index arithmetic and array interface.
    nominal = np.linspace(0.0, .012, len(radii))
    if np.allclose(radii, nominal, atol=0, rtol=4 * np.finfo(float).eps):
        return field
    return field, np.ascontiguousarray(radii)


def gun_inputs(profile, electro, gun):
    """Build the actual gun fields and material stops for physical and differential rays."""
    keys = (
        "r",
        "z",
        "voltage",
        "cut_index",
        "lookup",
        "origin",
        "inverse",
        "grad",
        "phi0",
    )
    arrays = tuple(electro[k] for k in keys)
    r, z, phi = arrays[:3]
    support = 0.01 * np.minimum(np.maximum(0.0, z), profile["minimum_ring_bore_m"])
    idx = np.maximum(0, np.searchsorted(r, support, side="right") - 1)
    idx[idx < 2] = 0
    ss = r[idx] ** 2
    slope = np.divide(
        phi[idx, np.arange(len(z))] - phi[0], ss, out=np.zeros(len(z)), where=ss > 0
    )
    metal = np.array(
        [
            [row[k] for k in ("start_m", "stop_m", "inner_m", "outer_m")]
            for row in profile["gun_stops"]
        ]
    )
    gun_exit_m = float(profile.get("gun_exit_m", .45))
    if not np.isclose(gun_exit_m, float(gun.get("gun_exit_m", .45)), rtol=0, atol=1e-14):
        raise ValueError("Magnetic gun table and physical interception profile have different exit ports")
    if "polar_field_T" in gun:
        mag = gun_polar_input(gun)
    else:
        if abs(gun_exit_m - .45) > 1e-14:
            raise ValueError("A changed gun length requires its regenerated magnetic bore table")
        mag = np.ascontiguousarray(
            CubicSpline(gun["z_m"], gun["coeff"], axis=0).c.transpose(1, 2, 3, 0)
        )
    return (*arrays, ss, slope), mag, metal


def run(output, *, profile=None, profile_path=None):
    if profile_path is not None:
        if profile is not None:
            raise ValueError("Select a working point by path or by profile.")
        profile = load_profile(profile_path)
    if profile is None:
        path = default_fem_profile()
        if not path.is_file():
            raise ValueError(CURRENT_FIELD_STATUS)
        profile = load_profile(path)
        if profile.get("format") != "nanoprobe-total-field-v1":
            raise ValueError("The default working point has no verified total-field FEM solution.")
    if profile.get("inputs_only") is True:
        raise ValueError("Use mode fem, run and wait in the optics terminal to generate a new particle population.")
    if profile.get("format") == "nanoprobe-total-field-v1":
        import subprocess
        import sys
        manifest = profile_path if profile_path is not None else default_fem_profile()
        if profile != load_profile(manifest):
            raise ValueError("The selected current-field profile changed before tracing.")
        subprocess.run([sys.executable, str(bundled_root() / "tools/nanoprobe_total_field/replay.py"),
                        str(Path(output).resolve()), "--profile", str(manifest)], check=True)
        return
    from numba import get_num_threads, set_num_threads
    from temsim.physics.condenser_relay import (
        beam_widths,
        gun_object_and_fan,
        source_images,
    )
    from temsim.physics.fei_tip_transport import transport
    from temsim.physics.joint_fem_column import propagate

    measured_relay = profile.get("measured_relay")
    if measured_relay and measured_relay.get("field_sha256") != profile["solution_sha256"]:
        raise ValueError("The saved corrector measurements refer to a different magnetic field")
    inputs = {key: input_file(profile, key) for key in profile["assets"]}
    set_num_threads(min(12, get_num_threads()))
    with (
        np.load(inputs["gun_electric"]) as electro,
        np.load(inputs["gun_magnetic"]) as gun,
        np.load(inputs["column_magnetic"]) as column,
        np.load(inputs["tracking"]) as mesh,
    ):
        receipts = [
            json.loads(str(gun["receipt"])),
            json.loads(str(column["receipt"])),
            *json.loads(str(column["layer_receipts"])),
        ]
        for data in receipts:
            if (
                data["solution_sha256"] != profile["solution_sha256"]
                or data["bias_A"] != profile["excitation_A"]
            ):
                raise ValueError(
                    "Field samples and winding currents belong to different FEM solutions"
                )
        if str(electro["sha"]) != profile["electric_sha"]:
            raise ValueError("Gun electrostatic geometry mismatch")
        ef, mag, metal = gun_inputs(profile, electro, gun)
        phase, weights = mesh["phase"], mesh["weight_uA"]
        if (
            not isinstance(profile["source_count"], int)
            or profile["source_count"] < 1000
            or phase.shape != (profile["source_count"], 6)
            or weights.shape != (len(phase),)
            or not np.isfinite(phase).all()
            or not np.isfinite(weights).all() or not np.all(weights > 0)
            or not np.isclose(weights.sum(), profile["source_current_uA"])
        ):
            raise ValueError("Invalid physical tip population")
        phase, weights, source_sha = paired_tip_population(
            phase, weights, sampling=str(mesh["source_sampling"]) if "source_sampling" in mesh else None
        )
        gun_exit_m = float(profile.get("gun_exit_m", .45))
        if not np.isclose(mesh["z"][0], gun_exit_m, rtol=0, atol=1e-14):
            raise ValueError("The selected column tracking grid starts at a different gun exit")
        gun_z = np.unique(
            np.r_[np.linspace(0, 0.040, 161), np.linspace(0.040, gun_exit_m, 165)]
        )
        events, ends, gun_paths = transport(
            phase, ef, mag, metal, gun_z, len(phase), 0.5, gun_exit_m=gun_exit_m
        )
        if np.any(events < -2):
            raise ValueError("Unresolved first hit in the gun")
        ids = np.flatnonzero(events == -1)
        object_z, fan_at_gun_exit = gun_object_and_fan(ef, mag, metal, gun_exit_m)
        states = np.concatenate((ends[ids], fan_at_gun_exit))
        endpoint, loss, tracks, column_z = propagate(mesh, column, states)
        # The independent optical probes never enter current, landing or waist statistics.
        fan_paths = tracks[len(ids) :]
        endpoint, loss, column_paths = (
            endpoint[: len(ids)],
            loss[: len(ids)],
            tracks[: len(ids)],
        )
        upper = column_z <= 1.070000001 + (gun_exit_m - .45)
        relay_z = column_z[upper]
        owners = np.flatnonzero(mesh["keys"] == "condenser_aperture_2")
        foil_radius = profile["c2_aperture_um"] * 0.5e-6
        foil_spans = np.isin(mesh["owner"], owners) & np.isclose(
            mesh["radius"], foil_radius, rtol=1e-8, atol=1e-12
        )
        if not np.any(foil_spans):
            raise ValueError("The tracking geometry has no matching C2 aperture foil")
        foil_last = np.flatnonzero(foil_spans)[-1]
        after_foil = (loss == -1) | (loss > foil_last)
        accepted = column_paths[after_foil][:, upper]
        accepted_weights = weights[ids[after_foil]]
        live_width, column_waists = beam_widths(column_z, column_paths, weights[ids])
        accepted_width, accepted_waists = beam_widths(
            relay_z, accepted, accepted_weights
        )
        full_images = source_images(column_z, fan_paths)
        images = [image for image in full_images if image["z_mm"] <= 1000 * relay_z[-1]]
        selected_accepted = np.linspace(
            0, len(accepted) - 1, min(len(accepted), 40), dtype=int
        )
        relay_summary = dict(
            interlens_interval_mm=profile.get("c1_interlens_interval_mm"),
            gun_object_z_mm=None if object_z is None else float(1000 * object_z),
            angular_step_urad=1.0,
            position_step_um=0.1,
            source_images=images,
            C2_foil_exit_z_mm=float(1000 * mesh["z"][foil_last + 1]),
            C2_transmitted=int(after_foil.sum()),
            C2_transmitted_nA=float(1000 * accepted_weights.sum()),
            C2_bundle_waists_mm=accepted_waists,
            all_live_waists_mm={
                key: [z for z in roots if z <= relay_z[-1] * 1000]
                for key, roots in column_waists.items()
            },
        )
        surface = ids[loss == -1]
        if not len(surface):
            raise ValueError("No physical primaries reached the specimen")
        xy = endpoint[loss == -1, :2] * 1e6
        w = weights[surface]
        centre = np.average(xy, axis=0, weights=w)
        dist = np.linalg.norm(xy - centre, axis=1)
        order = np.argsort(dist)
        d95 = 2 * dist[order[np.searchsorted(np.cumsum(w[order]), 0.95 * w.sum())]]
        clipped = np.flatnonzero(loss >= 0)
        background = clipped[
            np.linspace(0, len(clipped) - 1, min(36, len(clipped)), dtype=int)
        ]
        selected = np.r_[np.flatnonzero(loss == -1), background]
        shown = ids[selected]
        z_mm = np.r_[gun_z, column_z[1:]] * 1000
        paths = (
            np.concatenate((gun_paths[shown], column_paths[selected, 1:]), axis=1)
            * 1000
        )
        summary = dict(
            profile=profile["name"],
            source_sampling=TIP_PAIR_SCHEMA,
            source_phase_current_sha256=source_sha,
            seed_archive_sha256=profile["assets"]["tracking"]["sha256"],
            field_sha256=profile["solution_sha256"],
            mesh_id=profile["mesh_id"],
            field_tables={k: v["sha256"] for k, v in profile["assets"].items()},
            matched_field_receipts=len(receipts),
            materials=profile["materials"],
            material_regions=profile["material_regions"],
            currents_A=profile["excitation_A"],
            tetrahedra=profile["tetrahedra"],
            gun_lens_V=profile["gun_lens_V"],
            c2_aperture_um=profile["c2_aperture_um"],
            emitted=len(phase),
            gun_exit=len(ids),
            sample=len(surface),
            effective_count=float(w.sum() ** 2 / (w @ w)),
            gun_exit_nA=float(weights[ids].sum() * 1000),
            sample_nA=float(w.sum() * 1000),
            specimen_z_mm=float(z_mm[-1]),
            D95_um=float(d95),
            condenser_relay=relay_summary,
            full_column_source_images=full_images,
            column_live_waists_mm=column_waists,
        )
        if measured_relay:
            downstream = column_z >= 1.0 + (gun_exit_m - .45)
            _, specimen_waists = beam_widths(
                column_z[downstream], column_paths[loss == -1][:, downstream], w
            )
            summary["measured_relay"] = measured_relay
            summary["specimen_cohort_waists_mm"] = specimen_waists
    output.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output / "trajectories.npz",
        z_mm=z_mm,
        paths_mm=paths,
        selected_ids=shown,
        emitter_weights_uA=weights,
        source_sampling=TIP_PAIR_SCHEMA,
        source_sha=source_sha,
        gun_events=events,
        gun_exit_ids=ids,
        column_loss=loss,
        gun_exit_phase=ends[ids],
        sample_slopes=endpoint[loss == -1, 2:],
        sample_ids=surface,
        sample_xy_um=xy,
        sample_weights_uA=w,
        relay_z_mm=relay_z * 1000,
        relay_live_rms_um=live_width[upper] * 1e6,
        relay_C2_rms_um=accepted_width * 1e6,
        relay_display_xy_um=accepted[selected_accepted] * 1e6,
        relay_display_ids=ids[after_foil][selected_accepted],
        C2_transmitted_ids=ids[after_foil],
    )
    from temsim.gui.joint_fem_figures import render

    render(output, summary)
    (output / "profile.json").write_text(
        json.dumps(profile, indent=2) + "\n", encoding="utf-8"
    )
    (output / "result.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--profile", type=Path, help="Replay this saved joint FEM operating point."
    )
    args = parser.parse_args()
    if args.profile is None and not default_fem_profile().is_file():
        parser.exit(2, CURRENT_FIELD_STATUS + "\nUse --profile only for an explicit archive replay.\n")
    run(args.output, profile_path=args.profile)


if __name__ == "__main__":
    main()
