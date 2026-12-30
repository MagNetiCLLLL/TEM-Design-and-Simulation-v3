"""Fixed-current outlet for Si [110] EELS in the Normal B FEM column."""

from __future__ import annotations

import numpy as np

from temsim.fem import camera_adapter, image_cartridge, image_column, projector_zoom, sa_mount
from temsim.fem import projector_calibration as cal, projector_transport as pt
from temsim.fem.profiles import load_profile
from temsim.fem.projector_turns import check_forward_limit
from temsim.module_manifest import read_document
from temsim.paths import project_root


def branch():
    """Locate the selected Energy Filter at its anchor after the retracted camera."""
    doc = read_document(project_root() / "configs/instruments/project_and_recording_system/EnergyFilter.toml")
    parts = {p["key"]: p for p in doc["parts"]}
    anchor = parts["energy_filter"]["local_center_z_mm"]
    aperture = parts["energy_filter_entrance_aperture"]["local_center_z_mm"]
    if not doc["module"]["energy_filter"] or abs(anchor - aperture) > 1.0e-7:
        raise ValueError("Misaligned EELS entrance")
    return (
        anchor - parts["camera"]["local_start_z_mm"],
        doc["geometry"]["vacuum_drift_inner_diameter_mm"] * 0.5,
    )


def assembly(profile):
    """Retain the calibrated Mh upstream image corrector through DP inclusive."""
    config = load_profile(project_root() / "configs/physics/normal_projector_cartridge.json")
    entry = next(row for row in config["branches"] if (row["mode"], row["target"]) == ("imaging", 100000))
    drive = projector_zoom.setting(entry, 100000)
    g = image_column.geometry(profile, "camera", shield=True, auxiliary=True)
    g = sa_mount.install(profile, camera_adapter.camera_adapter(profile, image_cartridge.aperture(g)))
    ol = float(config["objective_A"])
    field, corrector = image_column.assemble(profile, g, ol, drive)
    return field, g, ol, float(entry["reference_energy_eV"]), corrector


def calibrate(system):
    """Recheck the 200-fold crossover relay at the EELS aperture on each fresh field."""
    from . import projector_mesh

    field, geometry, ol, e, insert = system
    length, radius = branch()
    recipe = load_profile(project_root() / "configs/physics/eels_relay.json")
    if (
        recipe["schema"] != "normal-b-eels-relay-v1"
        or set(recipe["drives_A"]) != {"DL", "IL", "P1", "P2"}
        or not np.isfinite(list(recipe["drives_A"].values())).all()
    ):
        raise ValueError("Invalid Normal B EELS relay")
    currents = dict(recipe["drives_A"], OL=ol)
    amps = np.array([currents[k] for k in field.names])
    nodes = cal._nodes(field, geometry, e, sa_plane=True)
    sol = cal._result(nodes, geometry, amps, e)
    scale = float(sol.a[-1] + length * sol.c_per_mm[-1])
    angle = float(sol.b_mm[-1] + length * sol.d[-1])
    if (
        abs(scale - recipe["magnification"]) > 0.01
        or abs(angle) > 0.0001
        or not np.isclose(e, recipe["reference_ev"], rtol=0.0, atol=1.0e-6)
    ):
        raise ValueError("EELS relay no longer conjugates the installed aperture")
    tracer = pt.ProjectorTransport(field, geometry, currents, subdivide=2)
    info = dict(
        currents_a=currents,
        rotation_rad=float(sol.rotation_rad[-1]),
        magnification=scale,
        b_mm=angle,
        probe_reference_ev=e,
        sample_z_mm=geometry.sample_z_mm,
        camera_retracted_z_mm=geometry.detector_z_mm,
        drift_mm=length,
        drift_radius_mm=radius,
        cutoff_mrad=sol.cutoff_mrad,
        intermediate=sol.intermediate_planes(),
        field_sha256=field.meta["radial_basis_sha256"],
        mesh=field.meta["mesh"],
        transfer_fem=field.meta["transfer_fem"],
        image_corrector=insert,
        stops=geometry.summary()["stops"],
    )
    projector_mesh.verify_receipt(info)
    return tracer, info


def _drift(checkpoint, length):
    """Recover slopes from normalized transverse momentum in the field-free adapter."""
    if np.any(np.sum(checkpoint[:, 2:] ** 2, axis=1) >= 1.0):
        raise ValueError("A projector survivor has no forward velocity")
    tx = checkpoint[:, 2:] / np.sqrt(1.0 - np.sum(checkpoint[:, 2:] ** 2, axis=1))[:, None]
    return np.column_stack((checkpoint[:, :2] + length * tx, tx))


def trace(tracer, states, energy_ev, n_paths, length, radius, *, chunk=4096):
    """Continue every ID through the FEM lenses, physical bores and exit drift."""
    if np.any(tracer.field_samples[2][-1]) or np.any(tracer.hexes[-1]):
        raise ValueError("Projector field must end before the branch drift")
    states = np.ascontiguousarray(states, dtype=float)
    energy = np.broadcast_to(np.asarray(energy_ev, dtype=float), len(states))
    if (
        not len(states)
        or states.shape != (len(states), 4)
        or not np.isfinite(states).all()
        or not (np.isfinite([length, radius]).all() and length > 0 and radius > 0)
        or not np.isfinite(energy).all()
        or np.any(energy <= 0)
        or not 0 <= n_paths <= len(states)
        or np.any(np.hypot(states[:, 0], states[:, 1]) > tracer.radii[0])
    ):
        raise ValueError("Invalid EELS specimen exits")
    factors = pt.c * 0.001 / np.sqrt(energy * (energy + 2.0 * pt.REST_EV))
    obs = tracer.z[tracer.obs]
    ends = np.full((len(states), 4), np.nan)
    stops = np.empty(len(states), np.int32)
    stop_z = np.empty(len(states))
    checks = []
    if obs[-1] != tracer.z[-1] or chunk < max(1, n_paths):
        raise ValueError("Unexpected EELS path sampling")
    for j in range(0, len(states), chunk):
        sl = slice(j, j + chunk)
        xy, _, status, last = pt._trace(
            states[sl],
            factors[sl],
            False,
            tracer.z,
            tracer.coeff,
            tracer.dr,
            tracer.radii,
            tracer.owners,
            tracer.obs,
            n_paths if not j else 0,
            ends[sl],
            tracer.cs_index,
            tracer.excitation,
            tracer.hexes,
        )
        for i in np.flatnonzero(status == -2):
            row = check_forward_limit(tracer, states[sl], factors[sl], False, int(i), xy, status, last)
            checks.append(dict(row, index=int(i) + j))
        if not j:
            history = xy
        stops[sl], stop_z[sl] = status, last
        if len(states) > chunk:
            print(f"EELS projector {j + len(status)}/{len(states)}", flush=True)
    if np.any(stops == -2) or not np.isfinite(ends[stops == -1]).all():
        raise ValueError("Unclassified EELS projection losses")
    out = np.full_like(ends, np.nan)
    live = stops == -1
    out[live] = _drift(ends[live], length)
    # Round outlet. A straight segment between two points inside a convex
    # disk cannot cross the wall between them.
    rejected = live & (
        (np.linalg.norm(ends[:, :2], axis=1) >= radius) | (np.linalg.norm(out[:, :2], axis=1) >= radius)
    )
    stop_z[live] += length
    for i in np.flatnonzero(rejected):
        x, t = ends[i, :2], out[i, 2:]
        if x @ x >= radius**2:
            stop_z[i] = obs[-1]
        else:
            stop_z[i] = obs[-1] + (-x @ t + np.sqrt((x @ t) ** 2 - (t @ t) * (x @ x - radius**2))) / (t @ t)
    stops[rejected] = len(tracer.geometry.stops)
    out[rejected] = np.nan
    history = np.concatenate((history, out[:n_paths, None, :2]), axis=1)
    # Outward X in the left-handed spectrometer basis is opposite to column X.
    out[:, (0, 2)] *= -1.0
    return out, stops, stop_z, np.r_[obs, obs[-1] + length], history, checks
