"""Measure object displacement of actual open-beam camera hits at 30 mrad.

This is a second check against the fixed-angle, energy-quadrature pencils.
Carry the sign of the imaging transfer A through derotation. The detector
coordinate is in mm, the specimen landing in m and the residual in pm.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.physics.fei_tip_transport import REST_EV


RING_MRAD = (29.75, 30.25)


def directions(states, energy, calibration):
    """Mechanical angle and a near-axis canonical diagnostic for the same rays.

    Only the mechanical angle selects hits. The second result approximates
    arcsin(|P_perp|/p) using A_phi/r at the axis, as in the crossover survey.
    The full projector propagation itself uses the radial flux integral.
    """
    x, y, tx, ty = states.T
    slope = tx + 1j*ty
    magnitude = abs(slope)
    mechanical = np.arctan(magnitude)
    ref = calibration["energy_ev"]
    k = calibration["k0_per_mm"]*np.sqrt(ref*(ref+2*REST_EV)/(energy*(energy+2*REST_EV)))
    canonical = slope/np.hypot(1., magnitude) - 1j*k*(x+1j*y)*1.e3
    if not np.isfinite(canonical).all() or np.any(abs(canonical) >= 1.):
        raise ValueError("Invalid specimen momentum for the near-axis diagnostic")
    return mechanical*1000., np.arcsin(abs(canonical))*1000.


def displacements_pm(states, final_mm, calibration):
    """Subtract the recorded specimen coordinate without fitting any alignment."""
    a, theta = calibration["a"], calibration["rotation_rad"]
    if not np.isfinite([a, theta]).all() or not a:
        raise ValueError("Missing signed imaging scale or rotation")
    sensor = final_mm[:, 0] + 1j*final_mm[:, 1]
    origin = (states[:, 0]+1j*states[:, 1])*1.e3
    return (sensor*np.exp(-1j*theta)/a-origin)*1.e9


def statistics(err, energy, weight):
    """All input rays here are positive-current hits, with ungrouped energies."""
    if not len(weight):
        return dict(rays=0, current_pA=0., rms_pm=None)
    w = weight/weight.sum()
    mean = np.average(energy, weights=w)
    order = np.argsort(abs(err))
    limits = np.searchsorted(np.cumsum(w[order]), [.50, .95])
    values = abs(err[order[limits]])
    return dict(rays=len(weight), current_pA=float(weight.sum()*1.e6),
                effective_rays=float(1./(w@w)), mean_eV=float(mean),
                sd_eV=float(np.sqrt(w@(energy-mean)**2)),
                rms_pm=float(np.sqrt(w@abs(err)**2)),
                radius50_pm=float(values[0]), radius95_pm=float(values[1]))


def measure(rays, paths, calibration):
    """Join by source ID, keeping only active sensor hits and their original weights."""
    ids = rays["ray_ids"]
    n = len(ids)
    order = np.argsort(ids)
    observed = np.argsort(paths["all_ids"])
    if (ids.shape != (n,) or paths["all_ids"].shape != (n,) or len(np.unique(ids)) != n
            or not np.array_equal(ids[order], paths["all_ids"][observed])
            or not np.array_equal(rays["current_uA"][order], paths["current_uA"][observed])):
        raise ValueError("Source identifiers or weights disagree at the specimen")
    states = rays["end"][order]
    energy, weight = rays["energy_eV"][order], rays["current_uA"][order]
    hit, final = paths["all_hit"][observed], paths["final_mm"][observed]
    if (states.shape != (n, 4) or final.shape != (n, 2) or hit.dtype != np.bool_
            or any(q.shape != (n,) for q in (hit, energy, weight))
            or any(not np.isfinite(q).all() for q in (energy, weight, states, final[hit]))
            or np.any(energy <= 0.) or np.any(weight < 0.)):
        raise ValueError("Invalid open trajectory or camera state")
    mechanical, canonical = directions(states, energy, calibration)
    lo, hi = RING_MRAD
    incident = (mechanical >= lo) & (mechanical < hi) & (weight > 0.)
    live = hit & (weight > 0.)
    mask = live & incident
    if not mask.any():
        raise ValueError("No positive-current camera hits in the specified angular interval")
    err = displacements_pm(states[live], final[live], calibration)
    selected = err[incident[live]]
    e, w = energy[mask], weight[mask]
    ring = statistics(selected, e, w)
    difference = (canonical[mask]-mechanical[mask])*1000.
    ring.update(incident_rays=int(incident.sum()), incident_current_pA=float(weight[incident].sum()*1.e6),
                mechanical_mean_mrad=float(np.average(mechanical[mask], weights=w)),
                mechanical_range_mrad=[float(mechanical[mask].min()), float(mechanical[mask].max())],
                canonical_shift_rms_urad=float(np.sqrt(np.average(difference**2, weights=w))),
                canonical_shift_peak_urad=float(abs(difference).max()),
                canonical_membership_changes=int(np.count_nonzero(
                    live & (incident != ((canonical >= lo) & (canonical < hi))))))
    # Retain all energies. These bins only describe the selected population
    # after computing each individual error, including both distribution tails.
    cuts = [-.25, 0., .25]
    groups = np.searchsorted(cuts, e-calibration["energy_ev"], side="right")
    ring.update(energy_offset_edges_eV=cuts, by_energy=[
        statistics(selected[groups == i], e[groups == i], w[groups == i])
        for i in range(len(cuts)+1)])
    return dict(all_hits=statistics(err, energy[live], weight[live]), ring=ring)


def audit(illumination, projection):
    """Check both content hashes before matching a traced projection to its source."""
    source, rays = trial_trace(illumination, load_profile(default_fem_profile()))
    raw = (projection/"projection.json").read_bytes()
    receipt = json.loads(raw)
    cal = receipt["calibration"]
    archive = projection/"paths.npz"
    if (receipt["incident_sha256"] != source["field_sha256"]
            or receipt["incident_landings_sha256"] != source["landings_sha256"]
            or receipt["path_sha256"] != sha256(archive.read_bytes()).hexdigest()
            or receipt["validation"]["status"] != "PASS"
            or receipt["energy_source"] != "Individual specimen arrival energies"
            or receipt["specimen_rays"] != source["sample"]
            or (cal["mode"], cal["detector"], cal["target"]) != ("imaging", "camera", 100000.)
            or len(cal["intermediate_planes"]["images"]) != 4):
        raise ValueError("Require the matching 100,000x camera projection and individual energies")
    with np.load(archive, allow_pickle=False) as paths:
        if (paths["all_hit"].sum() != receipt["detector_rays"]
                or not np.isclose(paths["z_mm"][0], source["sample_z_mm"], rtol=0., atol=1.e-7)
                or not np.isclose(paths["z_mm"][-1], cal["detector_z_mm"], rtol=0., atol=1.e-7)):
            raise ValueError("Wrong sample, detector plane or hit census")
        result = measure(rays, paths, cal)
    if not np.isclose(result["all_hits"]["current_pA"], receipt["detector_pA"], rtol=1.e-10, atol=0.):
        raise ValueError("Camera current mismatch")
    return dict(schema="normal-b-open-ring-v1", projection_sha256=sha256(raw).hexdigest(),
                landings_sha256=source["landings_sha256"], path_sha256=receipt["path_sha256"],
                reference_eV=cal["energy_ev"], signed_a=cal["a"], rotation_rad=cal["rotation_rad"],
                k0_per_mm=cal["k0_per_mm"], mechanical_interval_mrad=list(RING_MRAD),
                scope="Open beam without specimen scattering. Match the measured specimen position, "
                      "energy, current and detector endpoint by ID. Derotate, divide by signed A, "
                      "then subtract the specimen coordinate. RMS and radii use current weights. "
                      "Effective rays describe weight concentration, independent draws are not assumed.",
                angle="Select by atan(hypot(dx/dz,dy/dz)), lower edge inclusive and upper exclusive. "
                      "The separate canonical-angle diagnostic uses asin(|P_perp|/p) with the near-axis "
                      "magnetic vector potential at each ray energy. The finite beam retains its native "
                      "joint distribution of directions, energies and specimen positions.",
                energy="No energy regrouping in either total. By-energy diagnostics use successive "
                       "half-open intervals relative to the fixed calibration, including both tails.",
                **result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path, help="Fresh Normal illumination directory")
    parser.add_argument("projection", type=Path, help="Directory with projection.json and paths.npz")
    parser.add_argument("output", type=Path, help="New audit JSON")
    args = parser.parse_args()
    result = audit(args.illumination, args.projection)
    with args.output.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for key in ("all_hits", "ring"):
        row = result[key]
        print(f"{key}  {row['rays']:,} rays, {row['current_pA']:.6f} pA, RMS {row['rms_pm']:.4f} pm")


if __name__ == "__main__":
    main()
