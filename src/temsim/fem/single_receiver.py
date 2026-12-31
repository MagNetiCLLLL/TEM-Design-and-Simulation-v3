"""Continue a fresh FEM electron through the selected specimen and powered relay.

The GUI supplies identities of the *current* illumination and projector. Saved
population paths are never substituted for a trajectory from the requested launch.
"""
from __future__ import annotations

from copy import copy, deepcopy
from hashlib import sha256
from pathlib import Path

import numpy as np

from temsim import single_ray_segments
from .column_readout import RECEIVERS, _Exit, _receiver_geometry
from .column_receiver import settings
from .column_specimen import scan_position
from .profiles import input_file, load_profile
from .projection_state import freeze_projection
from .projector import solve_projector, trial_trace
from .projector_session import local_basis
from .ray_paths import incident_lens_markers
from .single_electron import Emission, trace_electron


def _inputs(context, profile):
    from .illumination_mesh import verify_inputs
    from .relay import reference

    if not context.get("projection"):
        raise ValueError("Finish calibrating the current FEM projector before launching an electron.")
    directory = Path(context["trial"]) if context.get("trial") else None
    proposal = None
    if directory is not None and (directory/"result.json").is_file():
        report, _ = trial_trace(directory, profile)
        proposal = directory/"proposal.json"
        plan = report["illumination"]
        if (plan != load_profile(proposal) or plan["mode"] != context["illumination"]
                or ("mesh_lock" in plan and plan["mesh_lock"] != verify_inputs(profile))):
            raise ValueError("The active illumination or FEM mesh changed. Retrace the column.")
    else:
        report = load_profile(input_file(profile, "result") if directory is None
                              else directory/f"{profile['case']}-result.json")
        if report["field_sha256"] != profile["solution_sha256"] or report.get("illumination"):
            raise ValueError("The reference field cannot reproduce this custom illumination.")
    receipt = load_profile(Path(context["projection"])/"projection.json")
    held = freeze_projection(receipt)
    if (receipt["reference"] != reference(profile) or receipt["incident_sha256"] != report["field_sha256"]
            or (context.get("field_sha256") and context["field_sha256"] != report["field_sha256"])
            or held["mode"] != context["mode"]
            or (context.get("projection_sha256") and context["projection_sha256"] != receipt["path_sha256"])
            or (proposal is not None and (
                receipt.get("incident_landings_sha256") != report["landings_sha256"]
                or receipt.get("illumination_mode") != context["illumination"]))):
        raise ValueError("The selected projection is no longer bound to this FEM column.")
    return report, proposal, receipt, held


def _projector(profile, report, receipt, held, receiver, basis):
    """Keep all signed drives, including OL and image corrector, and inserted plates."""
    apertures = {s["key"]: 2000.*s["radius_mm"] for s in receipt["geometry"]["stops"]}
    model = held["model"]
    with local_basis(Path(basis) if basis else None):
        tracer, _ = solve_projector(
            profile, report, held["mode"], held["detector"], held_projection=held,
            selected_area_um=apertures.get("selected_area_aperture"),
            objective_um=apertures.get("objective_aperture"),
            compact=model in ("compact", "compact_linear"), nonlinear=model in ("nonlinear", "compact"))
    return _at_receiver(profile, tracer, receiver)


def _at_receiver(profile, tracer, receiver):
    if receiver != tracer.geometry.detector:
        from temsim.module_manifest import read_document

        # Only the field-free tail changes. Keep the original calibration
        # and all coefficient arrays intact for the next detector.
        tracer = copy(tracer)

        parts = {p["key"]: p for p in read_document(input_file(profile, "recording_manifest"))["parts"]}
        geometry = _receiver_geometry(tracer.geometry, receiver, parts)
        _change_receiver(tracer, geometry)
    # Observe every existing RK step. Neither FEM nodes nor step sizes change.
    tracer.obs = np.arange(len(tracer.z))
    return tracer


def _change_receiver(tracer, geometry):
    """Change only the terminal, verified field-free drift after the DPA."""
    exit_field = _Exit(tracer)
    planes = geometry.boundaries_mm
    tail = planes[planes > exit_field.z]
    if not len(tail) or exit_field.i+len(tail) >= len(tracer.z):
        raise ValueError("Unexpected geometry in the field-free receiver chamber")
    # All coefficients at and beyond this index were checked zero by _Exit.
    # No spline extension or extrapolation of a powered field is allowed.
    z = np.r_[tracer.z[:exit_field.i+1], tail]
    radii = geometry.radii_mm(z)
    owners = np.full(len(radii), -1, np.int32)
    mid = (z[1:]+z[:-1])*.5
    for i, (lo, hi, radius, _) in enumerate(geometry.stops):
        owners[(mid >= lo) & (mid <= hi) & (radii == radius)] = i
    if (owners < 0).any():
        raise ValueError("Unidentified stop in the receiver chamber")
    tracer.geometry, tracer.z, tracer.radii, tracer.owners = geometry, z, radii, owners


def _contact(a, b, radius):
    """First intersection of the final integration chord with a bore in mm."""
    delta = b-a
    u, v = a[:2], delta[:2]
    t = u@v
    length2 = v@v
    if not (u@u < radius**2 <= b[:2]@b[:2] and length2 > 0.):
        raise ValueError("Projector contact does not bracket the physical wall")
    return a+delta*((np.sqrt(t*t+length2*(radius**2-u@u))-t)/length2)


def _transport(tracer, state, energy):
    """Resolve a stop at its actual face or lateral wall, never at the last display sample."""
    from .projector_turns import TURNED

    result = tracer.trace(state[None], energy, keep=1, check_turns=True)
    k = result.stop_index[0]
    rows = np.column_stack((result.xy_mm[0], result.z_mm))
    rows = rows[np.isfinite(rows).all(axis=1)]
    if k == -1:
        return rows, "detected" if result.hit[0] else "missed", tracer.geometry.detector
    if result.turn_checks:
        check, = result.turn_checks
        contact = np.r_[check["xy_mm"], check["z_mm"]]
        rows = np.vstack((rows[rows[:, 2] < contact[2]], contact))
        if k == TURNED:
            return rows, "exited", "projector_axial_turn"
    elif rows[-1, 2] < result.stop_z_mm[0]:
        # The transport kernel suppresses the first point outside a cylindrical
        # wall. Recover this one RK endpoint only to intersect the last chord.
        j = len(rows)-1
        probe = copy(tracer)
        probe.z = tracer.z[:j+2]
        probe.obs = np.arange(len(probe.z))
        probe.radii = tracer.radii[:j+1].copy()
        probe.radii[-1] = np.inf
        b = probe.trace(state[None], energy, keep=1).final_mm[0]
        end = _contact(rows[-1], np.r_[b, probe.z[-1]], tracer.radii[j])
        rows = np.vstack((rows, end))
    return rows, "intercepted", tracer.geometry.stops[k][3]


def _carbon(state, energy, specimen, seed):
    """Draw one elastic channel for the incident direction from the installed carbon model.

    A single classical launch specifies one tilted plane wave, not the coherent
    probe pupil. Quantize only the *transfer* of transverse momentum so the
    direct beam retains the exact input direction. Do not renormalize losses
    beyond the multislice bandwidth into counts.
    """
    from .amorphous import CarbonFilm
    from .diffraction import wavelength_nm
    from .ronchigram import diffraction

    film = CarbonFilm(512, .012, thickness_nm=specimen["thickness_nm"], seed=specimen["seed"])
    slopes = state[2:]
    direction = slopes/np.sqrt(1.+slopes@slopes)
    dq = wavelength_nm(energy)/film.width_nm
    ix, iy = np.rint(direction/dq).astype(int)
    if 1000.*np.arctan(np.linalg.norm(slopes)) >= film.antialias_mrad(energy)[0]:
        raise ValueError("The incident ray exceeds the carbon multislice angular bandwidth.")
    x = (np.arange(film.pixels)-film.pixels//2)*(2.*np.pi/film.pixels)
    wave = np.exp(1j*(iy*x[:, None]+ix*x[None, :]))/film.pixels
    power = diffraction(film.propagate(wave, energy))
    if not 0. < power.sum() <= 1.+1.e-9:
        raise ValueError("Invalid carbon multislice exit probability")
    index = np.searchsorted(np.cumsum(power), np.random.default_rng(seed).random(), side="right")
    if index >= power.size:
        return None
    y, x = np.unravel_index(index, power.shape)
    outgoing = direction+dq*(np.array([x-ix, y-iy])-film.pixels//2)
    return outgoing/np.sqrt(1.-outgoing@outgoing)


def _markers(profile, report, receipt, receiver):
    markers = incident_lens_markers(profile, report)
    labels = {"C1_aperture": "C1 aperture", "condenser_aperture_2": "C2 aperture",
              "condenser_aperture_3": "C3 aperture", "gun_aperture": "Gun aperture"}
    for ring in load_profile(input_file(profile, "electrodes"))["request"]["rings"]:
        if ring["key"] in labels:
            markers.append((500.*(ring["start_m"]+ring["stop_m"]), labels[ring["key"]]))
    geometry = receipt["geometry"]
    markers.append((geometry["sample_z_mm"], "OL / specimen"))
    markers.extend((z, key) for key, z in geometry["lens_z_mm"].items())
    markers.extend((z, key) for key, z in (receipt["calibration"].get("image_corrector") or {}).get("z_mm", {}).items())
    for row in geometry["stops"]:
        if row["key"] in ("objective_aperture", "selected_area_aperture", "projection_chamber_dpa_aperture"):
            label = {"selected_area_aperture": "SA", "objective_aperture": "OL"}.get(row["key"], "DPA")
            markers.append((.5*(row["start_mm"]+row["end_mm"]), label+" aperture"))
    markers.append((geometry["planes_mm"][receiver], receiver))
    return [[name, float(z)] for z, name in sorted(markers)]


def _incident(session, profile, report, proposal, launch, reused):
    """Keep the calibrated field when only the tip coordinates change.

    The stored ray ends *before* scan shift and specimen interaction. Both
    operations must run again on private copies, even on an exact prefix hit.
    """
    if session is None:
        return trace_electron(Emission(**launch), profile=profile, proposal=proposal)
    from temsim.calculation_manifest import solver_source_identity
    from .single_electron import trace_electrons
    from .symmetry import trial_fields

    # _inputs has already checked the current mesh, active manifests, trial
    # and landings. Check the remaining launch assets even on a cache hit.
    for asset in ("winding_basis", "source_profile", "geometry_recipe"):
        input_file(profile, asset)
    plan = report["illumination"]
    key = single_ray_segments.signature(profile, plan, solver_source_identity())
    exact = single_ray_segments.signature(key.hex(), launch)
    if session.incident_key == exact:
        reused.extend(("gun", "illumination"))
        xyz, info = session.incident
        return xyz.copy(), deepcopy(info)
    if session.illumination_key != key:
        # An unsuccessful replacement must not leave a usable prefix from
        # another illumination or a relay bound to the preceding field.
        session.incident_key = session.incident = None
        session.illumination_key = session.illumination = None
        session.projector_key = session.projector = None
        fields = trial_fields(profile, plan)
        session.illumination_key, session.illumination = key, fields
    else:
        reused.append("illumination_fields")
    (xyz, info), = trace_electrons([Emission(**launch)], profile=profile, illumination=session.illumination)
    session.incident_key = exact
    session.incident = xyz.copy(), deepcopy(info)
    return xyz, info


def _relay(session, profile, report, receipt, held, receiver, basis, reused):
    if session is None or not receipt.get("field", {}).get("transfer_fem"):
        return _projector(profile, report, receipt, held, receiver, basis)
    from temsim.paths import project_root
    from .projector_mesh import verify_receipt

    verify_receipt(receipt)
    cartridge = project_root()/"configs/physics/normal_projector_cartridge.json"
    key = single_ray_segments.signature(session.illumination_key.hex(), held, receipt["field"],
                                        receipt["geometry"], sha256(cartridge.read_bytes()).hexdigest())
    if session.projector_key != key:
        session.projector = session.projector_key = None
        tracer = _projector(profile, report, receipt, held, held["detector"], basis)
        session.projector_key, session.projector = key, tracer
    else:
        reused.append("projector_fields")
    return _at_receiver(profile, session.projector, receiver)


def trace_fem(context, launch):
    """Trace one emitted electron through the current GUI column to one physical readout."""
    profile = load_profile(context["profile"])
    report, proposal, receipt, held = _inputs(context, profile)
    receiver = context["receiver"]
    if receiver not in RECEIVERS:
        raise ValueError("Select an installed FEM column receiver.")
    specimen = settings(**context["specimen"])
    shift = scan_position(context.get("scan_nm", (0., 0.)))
    if np.linalg.norm(shift) > 1.:
        raise ValueError("The small-field FEM scan model is limited to a 1 nm displacement.")
    # Unlocked research profiles may carry external fields with their own
    # dependency rules. Keep the original uncached path for those profiles.
    locked = proposal is not None and report["illumination"].get("mesh_lock")
    session = single_ray_segments.current() if locked else None
    reused = []
    xyz, meta = _incident(session, profile, report, proposal, launch, reused)
    meta["reused_segments"] = reused
    if meta["field_sha256"] != receipt["incident_sha256"]:
        raise ValueError("The actual gun and illumination fields differ from the projector input.")
    meta.update(mode=held["mode"], illumination=context["illumination"],
                sample_reached=meta["outcome"] == "reached_specimen", inserted_detectors=[receiver],
                detector=receiver, detector_z_mm=receipt["geometry"]["planes_mm"][receiver],
                sample=specimen["specimen"], specimen=specimen, scan_nm=shift.tolist(),
                energy_loss_ev=0., projection=held, landmarks=_markers(profile, report, receipt, receiver))
    if meta["outcome"] != "reached_specimen":
        return xyz, meta
    if not np.isclose(xyz[-1, 2], receipt["geometry"]["sample_z_mm"], atol=1.e-7, rtol=0.):
        raise ValueError("Discontinuous FEM specimen handoff")
    # The column AC model translates the pupil without a canonical tilt.
    state = np.r_[xyz[-1, :2], meta["specimen_slope_xy"]]
    energy = meta["final_energy_ev"]
    tracer = _relay(session, profile, report, receipt, held, receiver, context.get("basis"), reused)
    if shift.any():
        from scipy.constants import c
        from .projector_transport import REST_EV

        delta = shift*1.e-6
        state[:2] += delta
        k = .5*tracer.sample_bz_t*c*.001/np.sqrt(energy*(energy+2.*REST_EV))
        u = state[2:]/np.sqrt(1.+state[2:]@state[2:])+k*np.array([-delta[1], delta[0]])
        state[2:] = u/np.sqrt(1.-u@u)
        xyz[-1, :2] = state[:2]
    if specimen["specimen"] == "amorphous_carbon":
        seed = context.get("seed")
        if seed is None:
            seed = int.from_bytes(sha256(state.astype("<f8").tobytes()).digest()[:8], "little")
        meta.update(scattering="elastic plane-wave multislice", scattering_seed=seed)
        outgoing = _carbon(state, energy, specimen, seed)
        if outgoing is None:
            meta.update(outcome="exited", component="carbon_multislice_bandwidth")
            return xyz, meta
        state[2:] = outgoing
    meta["specimen_exit_slope_xy"] = state[2:].tolist()
    continuation, meta["outcome"], meta["component"] = _transport(tracer, state, energy)
    if not np.allclose(continuation[0], xyz[-1], rtol=0., atol=1.e-7):
        raise ValueError("The FEM ray failed to join the projector entrance")
    xyz = np.vstack((xyz, continuation[1:]))
    if meta["outcome"] == "detected":
        from temsim.single_ray_cache import fem_clearance
        meta["clearance_mm"] = fem_clearance(profile, receipt, xyz, meta)
    return xyz, meta
