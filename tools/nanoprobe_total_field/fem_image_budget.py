"""Object-referred contributions of the installed FEM imaging column at fixed excitation.

At each cut we keep the full nonlinear prefix, then transport its state by the
first derivative of the remaining relay on axis. Successive differences are a
signed decomposition for the chosen boundaries. No field is turned off.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.constants import c

from temsim.fem import eels_mesh, illumination_mesh, projector, projector_mesh
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector_transport import _trace, REST_EV
from tools.nanoprobe_total_field.image_corrector_fit import rays
from tools.nanoprobe_total_field.image_chromatic_audit import energy_measure
from tools.nanoprobe_total_field.image_joint_audit import coefficients, statistics
from tools.nanoprobe_total_field.image_band_audit import average


def mesh_ids(profile):
    validate_active_fem_profile(profile)
    eels_mesh.load()
    projector_mesh.load()
    return dict(column=illumination_mesh.verify_inputs(profile),
                eels=eels_mesh.MESH_SHA256, projector=projector_mesh.MESH_SHA256)


def transfer(tr, first, last, states, energy):
    """Reuse the actual RK nodes, bores and both normal and skew magnetic fields."""
    if tr.cs_index >= 0 or tr.hexes is None or tr.hexes.shape[1] != 11:
        raise ValueError("Expected the installed joint image corrector")
    if not 0 <= first < last < len(tr.z):
        raise ValueError("Invalid axial interval")
    states = np.ascontiguousarray(states, dtype=float)
    dest = np.full_like(states, np.nan)
    rigidity = np.full(len(states), c*.001/np.sqrt(energy*(energy+2*REST_EV)))
    stop = 2*last+1
    _, _, loss, _ = _trace(states, rigidity, True, tr.z[first:last+1], tr.coeff[2*first:stop],
                            tr.dr, tr.radii[first:last], tr.owners[first:last], np.array([0, last-first]),
                            0, dest, -1, tr.excitation, tr.hexes[2*first:stop])
    if np.any(loss != -1) or not np.isfinite(dest).all():
        raise ValueError("A diagnostic ray was intercepted before the cut")
    return dest


def tangent(apply, h=1.e-7):
    """Fourth-order symmetric derivative on the canonical axes, in mm and p/p0."""
    eye = h*np.eye(4)
    plus, minus, half, neg_half = np.split(apply(np.vstack((eye, -eye, .5*eye, -.5*eye))), 4)
    return ((4*(half-neg_half) - .5*(plus-minus))/(3*h)).T


def increments(initial, states, matrices):
    """Return linear image and additional image-plane displacements for each interval."""
    if len(states) != len(matrices) or not states:
        raise ValueError("Missing segment state or tangent")
    after = np.eye(4)[:2]
    parts = []
    for matrix, x, y in reversed(list(zip(matrices, [initial]+states[:-1], states, strict=True))):
        parts.append((y-x@matrix.T) @ after.T)
        after = after @ matrix
    return [initial @ after.T] + parts[::-1]


def ring_terms(error_nm):
    h = np.fft.fft(error_nm)/len(error_nm)
    return dict(**statistics(error_nm), radial_pm=float(h[0].real*1000.),
                tangential_pm=float(h[0].imag*1000.),
                harmonic_pm={str(k): float(abs(h[k])*1000) for k in (-6, -3, 3, 6)})


def decompose(tr, cal, stations, *, count=24):
    """Fit odd radial coefficients in direction cosine u and test the literal 30 mrad ring."""
    if count < 18 or count % 6:
        raise ValueError("Use an azimuth count divisible by six and above the sixth-harmonic Nyquist limit")
    phi = np.arange(count)*2*np.pi/count
    u = np.arange(1., 31.)*.001
    radii = np.r_[u, np.sin(.030)][:, None]
    angular = radii*np.exp(1j*phi)
    launch = np.zeros((angular.size, 4))
    launch[:, 2:] = np.c_[angular.real.ravel(), angular.imag.ravel()]
    cuts = [int(np.argmin(abs(tr.z-z))) for _, z in stations]
    if cuts[0] != 0 or cuts[-1] != len(tr.z)-1 or np.any(np.diff(cuts) <= 0):
        raise ValueError("Cuts must be ordered from specimen to camera")
    states, matrices, check = [], [], []
    state = launch
    for i, j in zip(cuts[:-1], cuts[1:], strict=True):
        def apply(x):
            return transfer(tr, i, j, x, cal["energy_ev"])
        state = apply(state)
        states.append(state)
        matrices.append(tangent(apply))
        check.append(tangent(apply, h=5.e-8))
    if not np.all(tr.geometry.active(*state[:, :2].T)):
        raise ValueError("Missed camera at a diagnostic angle")
    def errors(maps):
        for part in increments(launch, states, maps):
            xy = (part[:, 0]+1j*part[:, 1]).reshape(angular.shape)
            yield xy*1.e6*np.exp(-1j*(cal["rotation_rad"]+phi))/cal["a"]
    budget = np.array(list(errors(matrices)))
    delta = np.array(list(errors(check)))-budget
    direct = rays(tr, cal, radii, phi, cal["energy_ev"])[0]
    closure = float(abs(budget.sum(axis=0)-direct).max()*1000.)
    if not np.isfinite(closure) or closure > .001:
        raise ValueError(f"Segmented trace differs from complete trace by {closure} pm")
    rows = []
    for k, ((name, _), term) in enumerate(zip(stations, budget, strict=True)):
        running = budget[:k+1].sum(axis=0)
        rows.append(dict(to=name, z_mm=float(tr.z[cuts[k]]), fits=coefficients(u, term[:-1]),
                         cumulative=coefficients(u, running[:-1]), ring=ring_terms(term[-1]),
                         accumulated_30=ring_terms(running[-1])))
    return dict(contributions=rows, closure_pm=closure,
                half_increment_max_change_pm=float(abs(delta).max()*1000.),
                fits=coefficients(u, direct[:-1]), ring=ring_terms(direct[-1]))

def planes(tr, field):
    """Use the installed magnetic windows rather than the mechanical lens labels."""
    windows = field["windows_mm"]
    centres = field["peak_z_mm"]
    return [("Linear", tr.z[0]), ("OL exit", windows["OL"][1]),
            ("DL entrance", windows["DL"][0]), ("DL peak", centres["DL"]),
            ("DL exit", windows["DL"][1]), ("IL entrance", windows["IL"][0]),
            ("IL exit", windows["IL"][1]), ("P1 exit", windows["P1"][1]),
            ("P2 exit", windows["P2"][1]), ("Camera", tr.z[-1])]


def diagnose(tr, cal, field, landings):
    """Measure optical point response independently of the finite illumination spot."""
    if cal["mode"] != "imaging" or cal["target"] != 100000 or tr.geometry.detector != "camera":
        raise ValueError("Expected 100,000x imaging on the camera")
    if len(cal["intermediate_planes"]["images"]) != 4:
        raise ValueError("Expected four intermediate real images")
    data = decompose(tr, cal, planes(tr, field))
    phi = np.arange(144)*np.pi/72
    ring = rays(tr, cal, np.sin(.030), phi, cal["energy_ev"])[0]
    energy, mass = energy_measure(landings)
    band = rays(tr, cal, np.sin(.030), phi[::6], energy[:, None])[0]
    mean = float(energy @ mass)
    wt = landings["current_uA"]/np.sum(landings["current_uA"])
    sigma = float(np.sqrt(wt @ (landings["energy_eV"]-mean)**2))
    angular_mean = mass @ band
    spread = average(band-angular_mean, mass)
    centred = statistics(angular_mean)["rms_pm"]
    if not np.isclose(np.hypot(centred, spread), average(band, mass), atol=1.e-9, rtol=1.e-10):
        raise ValueError("Mean and between-energy variance fail to recover total RMS")
    at_mean = rays(tr, cal, np.sin(.030), phi[::6], mean)[0]
    by_group = np.sqrt(np.mean(abs(band)**2, axis=1))*1000
    best = int(by_group.argmin())
    data.update(reference_144=ring_terms(ring), energy_128=dict(
        mean_eV=mean, full_sigma_eV=sigma, rms_of_mean_pm=centred,
        between_band_rms_pm=spread, sigma_eV=float(np.sqrt(((energy-mean)**2) @ mass)),
        energy_eV=energy.tolist(), current_fraction=mass.tolist(),
        rms_pm=average(band, mass),
        at_mean_pm=statistics(at_mean)["rms_pm"], best_bin_eV=float(energy[best]),
        by_energy_pm=by_group.tolist()))
    return data


def matched_spot(landing, paths, xy_blocks):
    """Back-project camera hits with the measured signed map (row vectors, mm)."""
    sid, cid = landing["ray_ids"], paths["all_ids"]
    si, ci = np.argsort(sid), np.argsort(cid)
    if (not np.array_equal(sid[si], cid[ci]) or np.unique(sid).size != len(sid)
            or not np.array_equal(landing["current_uA"][si], paths["current_uA"][ci])):
        raise ValueError("Specimen and camera particle IDs or weights disagree")
    hit = paths["all_hit"][ci]
    weights = landing["current_uA"][si][hit]
    if not len(weights) or not np.all(np.isfinite(weights)) or weights.min() < 0 or not weights.sum():
        raise ValueError("No valid transmitted beam current")
    camera = paths["final_mm"][ci][hit]
    specimen = landing["end"][si, :2][hit]*1.e3
    back = np.linalg.solve(np.asarray(xy_blocks)[:2].T, camera.T).T
    dr = back - specimen
    return dict(hits=len(weights), current_pA=float(weights.sum()*1.e6),
                rms_pm=float(1.e9*np.sqrt(np.average(np.sum(dr**2, axis=1), weights=weights))))


def audit(incident, projection):
    profile = load_profile(default_fem_profile())
    mesh = mesh_ids(profile)
    report, landing = projector.trial_trace(incident, profile)
    saved = load_profile(projection/"projection.json")
    projector_mesh.verify_receipt(saved)
    if (report["illumination"]["mode"] != "nano_probe" or
            saved["projection_family"] != "standard" or saved["incident_sha256"] != report["field_sha256"]
            or saved.get("incident_landings_sha256") != report["landings_sha256"]
            or report["illumination"]["mesh_lock"] != mesh["column"]
            or report["illumination"]["geometry"] != "split_return"
            or saved["specimen_rays"] != report["sample"]):
        raise ValueError("Select the matching Normal B Nanoprobe projection")
    packet = projection/"paths.npz"
    if hashlib.sha256(packet.read_bytes()).hexdigest() != saved["path_sha256"]:
        raise ValueError("Camera archive checksum mismatch")
    with np.load(packet, allow_pickle=False) as paths:
        spot = matched_spot(landing, paths, saved["validation"]["xy_blocks"])
    if (spot["hits"] != saved["detector_rays"]
            or not np.isclose(spot["current_pA"], saved["detector_pA"], atol=1.e-10, rtol=1.e-10)):
        raise ValueError("Camera census differs from projection receipt")
    from temsim.fem import projection_state
    held = projection_state.freeze_projection(saved) if saved.get("held_projector") else None
    tr, receipt = projector.solve_projector(profile, report, "imaging", "camera", target=100000.,
                                           projection_family="standard", held_projection=held)
    cal = receipt["calibration"]
    if any(saved[k] != json.loads(json.dumps(receipt[k]))
           for k in ("calibration", "geometry", "validation")):
        raise ValueError("Camera calibration or geometry has changed")
    result = diagnose(tr, cal, receipt["field"], landing)
    from temsim.fem.sa_plane import sa_check
    from temsim.fem.zoom_survey import _axis
    from temsim.fem.projector_zoom import ANGLE_DEG
    result.update(matched_spot=spot, sa=sa_check(tr, cal), axis=_axis(receipt["validation"], ANGLE_DEG),
                  settings=projection_state.freeze_projection(receipt))
    return dict(mesh=mesh, landings_sha256=report["landings_sha256"],
                reference_energy_eV=cal["energy_ev"], current_A=cal["currents_a"],
                field_sha256=report["field_sha256"], **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incident", type=Path)
    parser.add_argument("projection", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    data = audit(args.incident, args.projection)
    args.output.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Reference 30 mrad (pm)", data["reference_144"]["rms_pm"])
    print("Current-weighted 128 energy groups (pm)", data["energy_128"]["rms_pm"])
    print("Angular fit through ninth order", data["fits"]["9"])


if __name__ == "__main__":
    main()
