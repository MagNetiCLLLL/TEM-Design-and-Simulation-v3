"""Calibrated projector and physical continuation of the displayed FEM ray population."""
from __future__ import annotations

from copy import deepcopy
from dataclasses import replace
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.special import betainc

from temsim.fem import objective_coil, projection_state
from temsim.fem.illumination import packs
from temsim.fem.profiles import input_file, load_profile
from temsim.fem.projector_calibration import calibrate
from temsim.fem.projector_field import projector_field
from temsim.fem.projector_geometry import projector_geometry
from temsim.fem.projector_transport import ProjectorTransport
from temsim.fem.relay import reference


def imaging_default(report, projection_family=None):
    """Initial target for a fresh relay, never an instruction to reset an active one."""
    family = projection_family or projection_state.initial_family(report.get("illumination", {}).get("mode"))
    return 10000. if family == "wide" else 100000.


def objective_current(profile, report):
    plan = report.get("illumination")
    if plan:
        if plan["reference"] != reference(profile) or plan["field_sha256"] != report["field_sha256"]:
            raise ValueError("FEM trial differs from the active reference or trace")
        currents = plan["current_A"]
    else:
        if (report.get("solution_sha256", report["field_sha256"]) != profile["solution_sha256"]
                or report["electrode_request_sha256"] != profile["electrode_request_sha256"]):
            raise ValueError("Illumination and projector belong to different instruments")
        if "current_A" not in report and report["field_sha256"] != profile["solution_sha256"]:
            raise ValueError("A modified incident field needs its own objective excitation")
        currents = report.get("current_A", profile["current_A"])
    keys = packs(currents, "OL")
    if len(keys) != 2:
        raise ValueError("The post-field requires the original series objective packs")
    return currents[keys[0]]


def _coil_post_field(field, spec, spectrum):
    """Replace OL alone with the signed downstream half of the incident P2 solve.

    The calibration fits only DL through P2. Normalize the complete main
    and ring field by the frozen series current for its existing OL slot.
    The radial flux integrator recovers Br from the windowed Bz.
    """
    main = spec["main_A"]
    meta = deepcopy(field.meta)
    start, end = meta["windows_mm"]["OL"]
    radius = meta["objective_bore_mm"]
    if (field.names[0] != "OL" or meta["material_model"] != "linear" or not main
            or abs(radius-2.88) > 1.e-7 or meta["ol_centre_mm"] != objective_coil.CENTER_MM
            or start != objective_coil.START_MM or abs(end+start-2.*objective_coil.CENTER_MM) > 1.e-8):
        raise ValueError("The projector and auxiliary objective require the same powered linear objective")
    z = field.z_mm
    active = z < end
    # Mirror only the one-mm C5 support taper. The coils and their fields
    # are asymmetric, so evaluate at the physical downstream coordinates.
    r = np.minimum(field.radii_mm, radius)
    bz = objective_coil.response(z[active], r, spectrum)[1]
    taper = betainc(6, 6, np.clip(end-z[active], 0., 1.))
    unit = field.bz_t_per_a.copy()
    bore = field.bz_t_per_a_r.copy()
    currents = field.currents_a.copy()
    currents[0] = main
    bore[:, :, 0] = 0.
    bore[active, :, 0] = bz*(taper/main)[:, None]
    unit[:, 0] = bore[:, 0, 0]
    if not np.isfinite(bore[:, :, 0]).all() or not np.any(unit[:, 0]):
        raise ValueError("Invalid auxiliary objective post-field")
    for k in ("ol_3d_to_rz_ratio", "ol_overlap_mm", "ol_overlap_max_difference_T",
              "ol_radial_overlap_max_difference_T"):
        meta.pop(k, None)
    peak = np.argmax(abs(unit[:, 0]))
    meta["peak_z_mm"]["OL"] = float(z[peak])
    meta["peak_t_per_a"]["OL"] = float(abs(unit[peak, 0]))
    meta.update(objective_field=deepcopy(spec), ol_sample_bz_t=float(bz[0, 0]),
                ol_downstream_taper_mm=1., ol_post_substeps=8, step_mm=float(z[1]-z[0]),
                basis_sha256=hashlib.sha256(unit).hexdigest(),
                radial_basis_sha256=hashlib.sha256(bore).hexdigest(),
                scope="Linear projector with the signed P2 objective post-field. "
                      "OL includes the fixed series packs and seven auxiliary rings, "
                      "normalized by their frozen main current. Only the support taper is mirrored.")
    return replace(field, bz_t_per_a=unit, bz_t_per_a_r=bore, currents_a=currents, meta=meta)


def verify_projector(tracer, solution):
    """Measure A and B again by tracing symmetric near-axis pencils in both lab directions."""
    states = np.zeros((8,4))
    size = 1.e-8
    states[::2] = size*np.eye(4)
    states[1::2] = -states[::2]
    result = tracer.trace(states, solution.energy_ev, canonical=True, keep=0)
    if np.any(result.stop_index != -1):
        raise ValueError("Paraxial reference trajectories are obstructed")
    blocks = (result.final_mm[::2]-result.final_mm[1::2])/(2*size)
    a, b = [float(np.linalg.norm(v, ord=2)) for v in (blocks[:2],blocks[2:])]
    diff = solution.mode == "diffraction"
    residual = a if diff else b
    scale_error = abs((b if diff else a)/solution.target-1.)
    measured = solution.validation.get("status") == "MEASURED"
    if not np.isfinite((a, b, scale_error)).all():
        raise ValueError("Non-finite paraxial pencil response")
    if not measured and (not residual <= solution.validation["tolerance"] or not scale_error <= .001):
        raise ValueError(f"Nonlinear pencil verification failed at {solution.detector}: "
                         f"residual {residual:.6g}, relative scale error {scale_error:.6g}")
    return dict(a_norm=a, b_norm_mm=b, relative_scale_error=scale_error, status="MEASURED" if measured else "PASS",
                canonical_step=size, xy_blocks=blocks.tolist())


def _normal_settings(profile, report, mode, detector, target, ol, energy, *, manual=False, projection_family=None, previous=False, equivalent=False, original_insert=False, prior_joint=False, prior_band=False, prior_chromatic=False):
    """Use the dedicated settings only on the matching installed Normal B column."""
    from temsim.fem.normal_default import matches_b_projector
    from temsim.paths import project_root

    plan = report.get("illumination") or {}
    family = projection_family or projection_state.initial_family(plan.get("mode"))
    current = not any((previous, equivalent, original_insert, prior_joint, prior_band, prior_chromatic))
    if detector not in ("camera", "flu_screen"):
        return None
    installed = (current and plan.get("mode") in ("nano_probe", "micro_probe")
                 and plan.get("geometry") in ("split_return", "split"))
    if installed and plan["geometry"] == "split_return":
        from .normal_default import check_dual_gap
        check_dual_gap(plan)
    elif not (installed and projection_state.on_b_column(report, profile)) and not matches_b_projector(report, profile):
        return None
    screen = installed and mode == "imaging" and detector == "flu_screen"
    paired = installed and family == "standard" and mode == "diffraction" and target in (None, 50.)
    name, schema = (("normal_projector.json", "normal-b-projection-v1") if previous else
                    ("normal_projector_cs.json", "normal-b-projection-v2") if equivalent else
                    ("normal_projector_3d.json" if original_insert else
                     "normal_projector_joint.json" if prior_joint else
                     "normal_projector_band.json" if prior_band else "normal_projector_chromatic.json" if prior_chromatic else
                     "normal_projector_cartridge.json",
                     "normal-b-projection-v3"))
    config = load_profile(project_root()/"configs/physics"/name)
    if config["schema"] != schema:
        raise ValueError("Unknown Normal B projector settings")
    if config["voltage_V"] != energy or (config["objective_A"] != ol and not manual):
        if installed:
            raise ValueError("Projection calibration requires the reference high tension and objective current")
        return None
    if target is None:
        from .projector_zoom import SCREEN_MAGNIFICATION
        target = SCREEN_MAGNIFICATION if screen else (50. if mode == "diffraction" else 100000.)
    if name == "normal_projector_cartridge.json":
        from . import diffraction_zoom, projector_zoom
        beam = projection_state.table_for(family)
        image = (mode, detector) == ("imaging", "camera") and target in projector_zoom.TARGETS
        diff = (mode == "diffraction" and beam == "micro_probe"
                and (detector == "camera" and target in diffraction_zoom.LENGTHS
                     or detector == "flu_screen" and target == 50.))
        if screen and target != projector_zoom.SCREEN_MAGNIFICATION:
            raise ValueError("Normal B vacuum screen imaging requires the calibrated 50,000x setting")
        if image or diff or screen or paired:
            reference_entry, = (row for row in config["branches"]
                                if (row["mode"], row["detector"], row["target"]) == ("imaging", "camera", 100000))
            if paired:
                return config, projector_zoom.probe_diffraction_setting(reference_entry, detector)
            if screen:
                return config, projector_zoom.probe_screen_setting(reference_entry, illumination_mode=beam)
            if diff:
                return config, diffraction_zoom.setting(reference_entry, target, detector)
            return config, projector_zoom.setting(reference_entry, target, illumination_mode=beam)
    for entry in config["branches"]:
        if (entry["mode"], entry["detector"], entry["target"]) == (mode, detector, target):
            return config, entry
    return None


def normal_projection_drives(profile, report, mode, detector, target, ol, energy, *, projection_family=None, previous=False, equivalent=False, original_insert=False, prior_joint=False, prior_band=False, prior_chromatic=False):
    """Select by the gun high tension in volts, independent of the imaging reference energy."""
    settings = _normal_settings(profile, report, mode, detector, target, ol, energy,
                                projection_family=projection_family, previous=previous, equivalent=equivalent, original_insert=original_insert, prior_joint=prior_joint, prior_band=prior_band, prior_chromatic=prior_chromatic)
    return settings[1]["drives_A"] if settings else None


def _held_live_transport(field, geometry, mode, target, energy, amps, *, subdivision,
                         verification_fields, **checks):
    """Build the RK field while the independent held-current transfer is checked."""
    from concurrent.futures import ThreadPoolExecutor

    from .projector_calibration import validate_setting

    # Both operations read the same immutable fields. Only the caller invokes
    # parallel Numba tracing, after both the ordinary and refined checks pass.
    drives = dict(zip(field.names, map(float, amps), strict=True))
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending = pool.submit(validate_setting, field, geometry, mode, target, energy, amps, **checks)
        tracer = ProjectorTransport(field, geometry, drives, subdivide=subdivision,
                                    verification_fields=verification_fields, live_grid=True)
        solution = pending.result()
    if solution.currents_a != drives:
        raise ValueError("Held projector currents changed during verification")
    return solution, tracer


def solve_projector(profile, report, mode, detector, *, target=None, objective_um=None,
                    projection_family=None, held_projection=None,
                    selected_area_um=None, step_mm=.05, pitch_mm=.5, nonlinear=False, compact=False,
                    experimental_mesh=False,
                    include_profiles=False, baseline=False, previous=False, equivalent=False, original_insert=False,
                    prior_joint=False, prior_band=False, prior_chromatic=False, probe_diffraction=False,
                    retain_linear_basis=False):
    """Calibrate at one reference energy and hold every winding fixed during transport."""
    if pitch_mm != .5 and not (experimental_mesh or compact or nonlinear):
        raise ValueError("The installed projector mesh is fixed. Use experimental_mesh=True for a resolution study.")
    if sum((baseline, previous, equivalent, original_insert, prior_joint, prior_band, prior_chromatic)) > 1:
        raise ValueError("Select only one historical Normal B calibration")
    ol = objective_current(profile, report)
    plan = report.get("illumination") or {}
    if held_projection is not None:
        projection_family = projection_family or held_projection["family"]
        if target is None:
            target = held_projection["target"]
    family = projection_family or projection_state.initial_family(plan.get("mode"))
    if family not in projection_state.FAMILIES:
        raise ValueError("Unknown projection relay")
    if probe_diffraction:
        family = "wide"
    spec = plan.get("objective_field")
    use_coils = isinstance(spec, dict) and spec.get("schema") == objective_coil.SCHEMA
    if use_coils:
        from temsim.fem.symmetry import trial_fields
        if nonlinear:
            raise ValueError("The auxiliary objective requires a linear projector")
        # Rebuild and check the incident field hash before reusing its exact
        # spectrum. This also checks both series drives and the P2 basis hash.
        spectrum = trial_fields(profile, plan)[0]["coil_spectrum"]
        # The default .05 mm interval under-resolves the stronger post-field.
        if .025 < step_mm <= .25:
            step_mm = .025
    if mode == "imaging" and target is None:
        from .projector_zoom import SCREEN_MAGNIFICATION
        target = SCREEN_MAGNIFICATION if detector == "flu_screen" else imaging_default(report, family)
    energy = load_profile(input_file(profile, "electrodes"))["request"]["high_tension_v"]
    drives = corrector = insert = settings = mount = None
    manual = held_projection is not None and held_projection.get("manual_projector") is True
    live_basis = {} if retain_linear_basis else None
    check_sa = False
    if probe_diffraction:
        # Keep the actual convergent probe and fixed OL. Only borrow diffraction
        # winding settings, never an illumination mode or specimen population.
        from . import diffraction_zoom, normal_default
        if ((mode, detector) != ("diffraction", "camera") or plan.get("mode") != "nano_probe"
                or any((baseline, compact, use_coils, nonlinear, previous, equivalent, original_insert,
                        prior_joint, prior_band, prior_chromatic, experimental_mesh)) or pitch_mm != .5):
            raise ValueError("The Ronchigram requires the installed Normal B diffraction camera")
        normal_default.check_dual_gap(plan)
        from temsim.paths import project_root
        config = load_profile(project_root() / "configs/physics/normal_projector_cartridge.json")
        if (config["schema"] != "normal-b-projection-v3" or config["voltage_V"] != energy
                or config["objective_A"] != ol):
            raise ValueError("Match the installed objective and voltage for probe diffraction")
        ref, = (row for row in config["branches"] if (row["mode"], row["detector"], row["target"])
                == ("imaging", "camera", 100000))
        settings = config, diffraction_zoom.setting(ref, target)
    elif not (baseline or compact or use_coils or nonlinear):
        settings = _normal_settings(profile, report, mode, detector, target, ol, energy,
                                    manual=manual, projection_family=family, previous=previous, equivalent=equivalent, original_insert=original_insert, prior_joint=prior_joint, prior_band=prior_band, prior_chromatic=prior_chromatic)
    if settings:
        config, entry = settings
        drives = entry["drives_A"]
    elif previous or equivalent or original_insert or prior_joint or prior_band or prior_chromatic:
        raise ValueError("Historical Normal B calibration unavailable at this setting")
    if settings and not (previous or equivalent):
        from temsim.fem import image_column
        if ("dp_rad" in entry) == original_insert:
            raise ValueError("The data do not describe the selected image corrector")
        geometry = image_column.geometry(profile, detector, objective_um, selected_area_um,
                                         shield=not original_insert, auxiliary="trim_rad" in entry,
                                         _live_basis=live_basis if "cartridge_A" in entry else None)
        if 'cartridge_A' in entry:
            from .image_cartridge import aperture
            geometry = aperture(geometry)
        if entry.get("camera_adapter"):
            from .camera_adapter import camera_adapter
            if "zoom_band" not in entry and not entry.get("diffraction_zoom"):
                raise ValueError("The camera adapter requires a calibrated B preset")
            geometry = camera_adapter(profile, geometry, wide=entry["wide_exit"])
        if 'cartridge_A' in entry:
            from .sa_mount import install, mount_manifest
            geometry = install(profile, geometry)
            mount = mount_manifest()
            check_sa = ("zoom_band" in entry or mode == "diffraction"
                        or selected_area_um is not None)
        if "trim_rad" in entry:
            # One fixed optical setting for the whole incident energy distribution.
            # Do not shift individual particle energies or the gun high voltage.
            energy = float(entry.get("reference_energy_eV",energy))
            if not abs(energy-config["voltage_V"]) < 2.:
                raise ValueError("Imaging calibration lies outside the source band")
        if manual and "image_currents_a" in held_projection:
            from .image_drives import manual_entry, read

            requested = held_projection["image_currents_a"]
            nominal = read(dict(currents_a=entry["insert_A"],
                                rotation_rad=dict(DP=entry["dp_rad"], **entry["trim_rad"])))
            if requested != nominal:
                entry = manual_entry(entry, requested)
        field, insert = image_column.assemble(profile, geometry, ol, entry, step_mm, pitch_mm,
                                              live_basis=live_basis)
    else:
        geometry = projector_geometry(profile, detector, objective_um=objective_um,
                                      selected_area_um=selected_area_um)
        field = projector_field(profile, geometry.detector_z_mm, step_mm=step_mm, pitch_mm=pitch_mm,
                                compact=compact and not nonlinear)
        if use_coils:
            field = _coil_post_field(field, spec, spectrum)
    held = None
    if manual and (not mount or compact or nonlinear or experimental_mesh or not projection_state.on_b_column(report, profile)
                   or not settings or detector not in ("camera", "flu_screen")):
        raise ValueError("Manual currents require an installed linear B relay with fixed meshes")
    if held_projection is not None:
        held = projection_state.held_currents(held_projection, mode=mode, detector=detector,
                                             target=target, family=family, energy=energy, ol=ol)
    subdivision = 2 if mode == "imaging" or settings and (
        entry.get("diffraction_zoom") or entry.get("fixed_image_insert")) else 1
    tracer = None
    if nonlinear:
        from temsim.fem.projector_nonlinear import calibrate_nonlinear
        field, solution = calibrate_nonlinear(profile,field,geometry,mode,objective_a=ol,
            energy_ev=energy,target=target,pitch_mm=pitch_mm,compact=compact,held=held)
    else:
        if equivalent:
            from temsim.fem.post_objective import apply_trim
            field = apply_trim(field, ol)
            if mode == "imaging":
                corrector = config["cs_corrector"]
                if corrector["energy_ev"] != energy:
                    raise ValueError("Corrector energy differs from the installed voltage")
        rotation_deg = None
        if settings and ("zoom_band" in entry or entry.get("diffraction_zoom")):
            from .projector_zoom import ANGLE_DEG
            rotation_deg = ANGLE_DEG
        # Nanoprobe Mh is the high-angle reference. Its four projector currents were
        # fitted on the standard grid. Refining the OL integration for the SA check
        # must not refit them and undo that branch's finite-angle correction.
        reference_fit = check_sa and mode == "imaging" and entry.get("zoom_band") == "Mh" and not entry["wide_exit"]
        if held is None:
            solution = calibrate(field, geometry, mode, target=target, objective_a=ol, energy_ev=energy,
                                 drives=drives, rotation_deg=rotation_deg,
                                 sa_plane=check_sa and not reference_fit)
        if held is not None or reference_fit:
            from .projector_calibration import validate_setting
            amps = np.array(held if held is not None else [solution.currents_a[key] for key in field.names])
            checks = dict(rotation_deg=None if manual else rotation_deg, sa_plane=check_sa,
                          measure_only=manual)
            if held is not None and live_basis and "fields" in live_basis and corrector is None:
                solution, tracer = _held_live_transport(
                    field, geometry, mode, target, energy, amps, subdivision=subdivision,
                    verification_fields=live_basis["fields"], **checks)
            else:
                solution = validate_setting(field, geometry, mode, target, energy, amps, **checks)
    if tracer is None:
        tracer = ProjectorTransport(field, geometry, solution.currents_a,
                                    subdivide=subdivision, corrector=corrector,
                                    verification_fields=live_basis.get("fields") if live_basis else None,
                                    live_grid=bool(live_basis and "fields" in live_basis))
    if retain_linear_basis and settings and not nonlinear and corrector is None:
        tracer.linear_basis = field, subdivision
        if live_basis:
            tracer.live_insert = live_basis
    receipt = dict(reference=reference(profile), incident_sha256=report["field_sha256"],
                   projection_family=family, held_projector=held is not None,
                   field=field.meta, geometry=geometry.summary(), calibration=solution.report(),
                   validation=verify_projector(tracer, solution))
    if manual:
        receipt["manual_projector"] = True
    if plan.get("mode"):
        receipt["illumination_mode"] = plan["mode"]
        if plan["mode"] == "micro_probe" and mode == "diffraction" and "incident_cone" in report:
            receipt["incident_cone"] = report["incident_cone"]
        if "alpha95_mrad" in (report.get("geometric_probe") or {}):
            receipt["illumination_alpha95_mrad"] = report["geometric_probe"]["alpha95_mrad"]
        if "d95_nm" in (report.get("geometric_probe") or {}):
            receipt["illumination_d95_nm"] = report["geometric_probe"]["d95_nm"]
    if drives is not None:
        cal = receipt["calibration"]
        if entry.get("camera_adapter"):
            from .camera_adapter import adapter_manifest
            receipt["camera_adapter"] = adapter_manifest(wide=entry["wide_exit"])
        if mount:
            receipt["sa_mount"] = mount
        if check_sa and not manual:
            from .sa_plane import sa_check
            cal["sa_plane"] = sa_check(tracer, cal)
        cal["branch"] = config["schema"]
        if insert is not None:
            cal["image_corrector"] = insert
            if not original_insert and not prior_joint:
                cal["band_optimized"] = True
                cal["high_tension_V"] = config["voltage_V"]
                if 'cartridge_A' in entry:
                    cal['physical_objective'] = True
                if "post_axis_T" in entry:
                    cal["chromatic_trim"] = True
            if not manual and mode == "imaging" and len(cal["intermediate_planes"]["images"]) != 4:
                raise ValueError("Expected four intermediate real images in Normal B imaging")
            if manual:
                # The real field and all intermediate planes are retained. No
                # preset orientation, SA conjugacy or zoom claims survive an edit.
                pass
            elif entry.get("fixed_image_insert"):
                from .projector_zoom import probe_diffraction_readout
                cal["fixed_image_insert"] = True
                probe_diffraction_readout(cal, receipt["validation"])
            elif entry.get("probe_screen"):
                from .projector_zoom import probe_screen_readout
                cal["probe_screen"] = probe_screen_readout(cal, receipt["validation"])
            elif "zoom_band" in entry:
                from .projector_zoom import readout
                cal["zoom"] = readout(cal, receipt["validation"],
                                      illumination_mode=projection_state.table_for(family))
            if not manual and entry.get("diffraction_zoom"):
                from .diffraction_zoom import readout
                cal["diffraction_zoom"] = readout(cal, receipt["validation"])
        if corrector is not None:
            centre = [field.meta["peak_z_mm"][k] for k in field.names]
            images = cal["intermediate_planes"]["images"]
            if len(images) != 4 or not all(centre[i] < p["z_mm"] < centre[i+1]
                                           for i, p in enumerate(images)):
                raise ValueError("Expected one real specimen image in each projector interval")
            cal["cs_corrector"] = dict(corrector, units=["mm^-3", "mm^-5", "mm^-7"],
                scope="Rotational canonical multipole equivalent. Momentum impulse before DL, "
                      "fixed strengths scaled by inverse rigidity squared. No resolved multipole hardware.")
    if compact and not nonlinear:
        gain = field.meta["coil_a_per_input_a"]
        receipt["calibration"]["coil_currents_a"] = {
            name: gain[name]*amps for name, amps in solution.currents_a.items()}
    if held is not None and projection_state.freeze_projection(receipt) != held_projection:
        raise ValueError("Projection hardware or excitation changed. Check the relay before recalibrating.")
    if include_profiles and not compact and not nonlinear:
        from temsim.fem.projector_profiles import installed_lens_profiles
        receipt["lens_profiles"] = installed_lens_profiles(profile, field, solution.currents_a)
    if mount and not experimental_mesh:
        from . import projector_mesh
        projector_mesh.verify_receipt(receipt)
    return tracer, receipt


def trial_trace(directory, profile):
    report = load_profile(directory / "result.json")
    plan = report["illumination"]
    path = directory / "landings.npz"
    if (plan["reference"] != reference(profile) or plan["field_sha256"] != report["field_sha256"]
            or report["landings_sha256"] != hashlib.sha256(path.read_bytes()).hexdigest()):
        raise ValueError("Illumination reference, trial or rays have changed. Retrace the beam.")
    with np.load(path, allow_pickle=False) as archive:
        rays = dict(archive)
    if (len(rays["end"]) != report["sample"]
            or not np.isclose(rays["current_uA"].sum()*1000, report["sample_nA"], rtol=1.e-10, atol=0.)):
        raise ValueError("Illumination arrivals differ from the measured beam")
    if plan.get("mode") == "micro_probe":
        from .probe_screen import incident_cone
        report["incident_cone"] = incident_cone(rays["end"], rays["current_uA"])
    report.update(variant="illumination", beam_selection=dict(
        description=f"{plan['geometry']} geometry · {plan['mode']} · {plan['foil_diameter_um']:g} µm C2"))
    return report, rays


def _specimen(profile, directory):
    """Read the actual endpoint states, without differentiating displayed ray segments."""
    if directory is None:
        report = load_profile(input_file(profile,"result"))
        path = input_file(profile, "specimen_data")
    else:
        directory = Path(directory)
        if (directory/"result.json").is_file():
            report, rays = trial_trace(directory, profile)
            return report, rays["ray_ids"], rays["end"], rays["current_uA"], rays["energy_eV"]
        report = load_profile(directory/f"{profile['case']}-result.json")
        path = directory/f"{profile['case']}-landings.npz"
    if report["field_sha256"] != profile["solution_sha256"]:
        raise ValueError("Reference and specimen field identities differ")
    with np.load(path, allow_pickle=False) as d:
        if not np.isclose(float(d["specimen_z_mm"]), geometry_z := profile["specimen_upper_surface_z_mm"],
                          rtol=0, atol=1.e-7):
            raise ValueError(f"Unexpected specimen z, expected {geometry_z} mm")
        end = np.column_stack((d["xy_um"]*1.e-6, d["slopes_dx_dz_dy_dz"]))
        return report, d["source_ids"], end, d["current_nA"]*.001, None


def project_bundle(profile, directory, mode, detector, *, target=None, objective_um=None, record_receiver=False,
                   projection_family=None, held_projection=None, live_preview=None,
                   selected_area_um=None, step_mm=.05, pitch_mm=.5, nonlinear=False, compact=False,
                   experimental_mesh=False,
                   baseline=False, previous=False, equivalent=False, original_insert=False, prior_joint=False, prior_band=False, prior_chromatic=False):
    """Keep a geometric reference. Optionally retain this exact relay for specimen-wave readout."""
    report, ids, end, current, energy = _specimen(profile, directory)
    if (len(ids) != report["sample"] or len(np.unique(ids)) != len(ids) or len(ids) == 0
            or ids.ndim != 1 or end.shape != (len(ids), 4) or current.shape != ids.shape
            or not np.isfinite(current).all() or np.any(current < 0.) or not current.sum() > 0.
            or not np.isclose(current.sum()*1.e3, report["sample_nA"], rtol=1.e-8, atol=0)):
        raise ValueError("No matched specimen arrivals for projector continuation")
    tracer, receipt = solve_projector(profile, report, mode, detector, target=target,
                                      projection_family=projection_family, held_projection=held_projection,
                                      objective_um=objective_um, selected_area_um=selected_area_um,
                                      step_mm=step_mm, pitch_mm=pitch_mm, nonlinear=nonlinear, compact=compact,
                                      experimental_mesh=experimental_mesh,
                                      include_profiles=True, baseline=baseline, previous=previous,
                                      equivalent=equivalent, original_insert=original_insert, prior_joint=prior_joint, prior_band=prior_band, prior_chromatic=prior_chromatic)
    if directory is not None and "illumination" in report:
        # The field identity alone cannot distinguish launches with different seeds or energies.
        receipt["incident_landings_sha256"] = report["landings_sha256"]
    if energy is None:
        energy = np.full(len(ids), receipt["calibration"]["energy_ev"])
        receipt["energy_source"] = "Design energy (legacy landing file has no energy column)"
    else:
        receipt["energy_source"] = "Individual specimen arrival energies"
    # Use the exact display representatives of the upstream beam while scoring all arrivals.
    from temsim.fem.ray_paths import representative_indices
    selected = representative_indices(np.arange(len(ids)), 48 if directory is None or "illumination" not in report else 64)
    order = np.r_[selected, np.setdiff1d(np.arange(len(ids)), selected)]
    states = end[order].copy()
    states[:, :2] *= 1.e3
    from temsim.fem.projector_turns import TURNED
    energies = np.broadcast_to(energy, len(ids))[order]
    if live_preview is not None and "incident_landings_sha256" in receipt:
        from .projector_preview import publish_live_preview
        publish_live_preview(live_preview, tracer, receipt, ids[selected], states[:len(selected)], energies[:len(selected)])
    if "zoom" in receipt["calibration"]:
        from .zoom_survey import survey
        receipt["zoom_survey"] = survey(tracer, receipt)
    if "diffraction_zoom" in receipt["calibration"]:
        from .diffraction_survey import survey
        receipt["diffraction_survey"] = survey(tracer, receipt)
    from .probe_screen import assessment
    task = assessment(report, mode, detector)
    receipt["measurement"] = task
    if task["task"] == "hrtem" and detector == "camera" and not receipt.get("manual_projector"):
        from .tem_evidence import hrtem_transfer
        receipt["hrtem_transfer"] = hrtem_transfer(tracer, receipt, energy_eV=energy, current_uA=current)
    if "image_corrector" in receipt["calibration"]:
        from temsim.fem.projector_crossovers import trace_with_crossovers
        from .projector_session import active
        reuse = (dict(ids=ids[order], windows=receipt["field"].get("windows_mm")) if active() else {})
        result, receipt["post_crossovers"] = trace_with_crossovers(
            tracer, states, energies, current[order], receipt["calibration"], keep=len(selected), **reuse)
    else:
        result = tracer.trace(states, energies, keep=len(selected), check_turns=True)
    if task["task"] == "diffraction_spots":
        from .probe_observation import direct_spot
        receipt["direct_spot"] = direct_spot(result.final_mm, result.hit, current[order])
    if task["task"] == "vacuum_probe" and not receipt.get("manual_projector"):
        from .probe_observation import vacuum_probe
        measurement = vacuum_probe(states, result.final_mm, result.hit, current[order], receipt["validation"])
        receipt["vacuum_probe"] = measurement
        task["status"] = measurement["status"]
    n = len(selected)
    turned = result.stop_index == TURNED
    blocked = result.stop_index >= 0
    missed = (result.stop_index == -1) & ~result.hit
    if not np.all(turned | blocked | missed | result.hit):
        raise ValueError("Unclassified open-beam trajectory")
    receipt.update(scope="Open-beam continuation without specimen scattering. Rays carry unequal currents.",
                   specimen_rays=len(ids), detector_rays=int(result.hit.sum()),
                   blocked=int(blocked.sum()), missed=int(missed.sum()), turned=int(turned.sum()),
                   turn_checks=[dict(row, source_id=int(ids[order[row["index"]]])) for row in result.turn_checks],
                   turned_pA=float(current[order][turned].sum()*1.e6),
                   blocked_pA=float(current[order][blocked].sum()*1.e6),
                   missed_pA=float(current[order][missed].sum()*1.e6),
                   sample_pA=float(current.sum()*1.e6),
                   detector_pA=float(current[order][result.hit].sum()*1.e6))
    transfer = {}
    if record_receiver and receipt.get("manual_projector") and not projection_state.receiver_transfer_supported(receipt):
        receipt["receiver_error"] = ("Manual projection is off-conjugate. Open-beam counts remain available. "
                                     "Calibrate the relay before using the specimen wave transfer.")
    elif record_receiver:
        from .column_readout import capture_all
        try:
            transfer = capture_all(tracer, receipt, profile)
        except (ValueError, ArithmeticError) as exc:
            # An unusable angular transfer must not discard the reference ray diagram.
            receipt["receiver_error"] = str(exc)
    return receipt, dict(z_mm=result.z_mm, xy_mm=result.xy_mm, source_ids=ids[selected],
                         hit=result.hit[:n], stop_index=result.stop_index[:n],
                         all_ids=ids[order], final_mm=result.final_mm, all_hit=result.hit,
                         all_stop_index=result.stop_index, all_stop_z_mm=result.stop_z_mm,
                         current_uA=current[order], **transfer)


def save_projection(directory, receipt, arrays):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(directory/"paths.npz", **arrays)
    receipt["path_sha256"] = hashlib.sha256((directory/"paths.npz").read_bytes()).hexdigest()
    (directory/"projection.json").write_text(json.dumps(receipt, indent=2, allow_nan=False)+"\n", encoding="utf-8")
