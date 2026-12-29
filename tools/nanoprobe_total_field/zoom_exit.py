"""Audit downstream vignetting independently of the camera hit counter."""
import argparse
from copy import copy
import csv
from pathlib import Path

import numpy as np

from temsim.fem.camera_adapter import (BORE, END, SHOULDER, START, STOCK_DPA,
                                       validate_adapter)
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector import solve_projector, trial_trace
from temsim.fem.projector_zoom import TARGETS
from temsim.fem.resources import limit_worker


def intercepts(geometry, z, xy, final, hit, stops, weights):
    """Extend two measured drift positions. Never add predicted hits to camera counts."""
    entered = np.isfinite(xy[:, 1]).all(axis=1)
    if (not z[0] < z[1] == SHOULDER or not np.isfinite(xy[entered]).all()
            or np.any((stops == -1) & ~entered) or np.any(hit & (stops != -1))):
        raise ValueError("Incomplete P2 exit observations")
    slope = (xy[entered, 1]-xy[entered, 0])/(z[1]-z[0])

    def at(plane):
        return xy[entered, 1]+(plane-z[1])*slope

    # The norm of a straight ray is convex along Z. Both faces bound every
    # cylindrical section, even for a ray crossing the axis between them.
    projected = at(END)
    continued = stops[entered] == -1
    on_chip = geometry.active(*projected.T)
    if (not np.allclose(projected[continued], final[stops == -1], rtol=0., atol=1.e-7)
            or not np.array_equal(hit[entered], continued & on_chip)):
        raise ValueError("Independent drift disagrees with the camera transport")
    dpa = np.maximum(*(np.linalg.norm(at(face), axis=1) for face in STOCK_DPA[:2]))
    at_bf = np.linalg.norm(at(START), axis=1)
    at_camera = np.linalg.norm(projected, axis=1)
    # The inlet already passed R10. The previous exit ran at R10 to BF
    # and R14 to the sensor, with a separate R6 differential pumping plate.
    old = on_chip & (dpa < STOCK_DPA[2]) & (at_bf < 10.) & (at_camera < BORE)
    lost = on_chip & ~continued
    if np.any(old & lost):
        raise ValueError("Wider outlet intercepted a ray admitted by the previous outlet")
    current = weights[entered]*1.e6
    return dict(specimen=len(weights), before_exit=int((~entered).sum()), entered=int(entered.sum()),
                aim_on_chip=int(on_chip.sum()), aim_off_chip=int((~on_chip).sum()),
                stock_would_hit=int(old.sum()), stock_would_hit_pA=float(current[old].sum()),
                lost_on_chip=int(lost.sum()), lost_on_chip_pA=float(current[lost].sum()),
                dpa_required_radius_mm=float(dpa[on_chip].max(initial=0.)),
                sensor_required_radius_mm=float(at_camera[on_chip].max(initial=0.)),
                detector=int(hit.sum()), detector_pA=float(weights[hit].sum()*1.e6))


def audit(tracer, receipt, rays, *, batch=4096):
    """Repeat the projection with independent observation nodes and each arrival energy."""
    validate_adapter(receipt)
    if receipt["illumination_mode"] != "micro_probe" or receipt["geometry"] != tracer.geometry.summary():
        raise ValueError("Expected the TEM Microprobe camera outlet")
    tr = copy(tracer)
    i, j = np.searchsorted(tr.z, [SHOULDER-5., SHOULDER])
    if (tr.z[j] != SHOULDER or i >= j or np.any(tr.coeff[2*i:]) or tr.cs_index >= 0
            or tr.hexes is not None and np.any(tr.hexes[2*i:])):
        raise ValueError("The P2 exit audit requires an exactly field-free drift")
    tr.obs = np.array([0, i, j, len(tr.z)-1])
    states = rays["end"].copy()
    states[:, :2] *= 1000.
    paths = []
    for a in range(0, len(states), batch):
        rows = slice(a, a+batch)
        paths.append(tr.trace(states[rows], rays["energy_eV"][rows], keep=len(states[rows]), check_turns=True))
    xy = np.concatenate([p.xy_mm[:, 1:3] for p in paths])
    stats = intercepts(tr.geometry, tr.z[[i, j]], xy, np.vstack([p.final_mm for p in paths]),
                       np.concatenate([p.hit for p in paths]), np.concatenate([p.stop_index for p in paths]),
                       rays["current_uA"])
    return dict(target=receipt["calibration"]["target"], **stats)


def square_grid(tracer, receipt):
    """Test the square outside the inscribed circle as well as its interior."""
    cal = receipt["calibration"]
    tr = copy(tracer)
    tr.obs = np.array([0, len(tr.z)-1])
    axis = np.linspace(-tr.geometry.outer_mm, tr.geometry.outer_mm, 33)
    ideal = (axis[:, None]+1j*axis).ravel()
    obj = ideal*np.exp(-1j*np.deg2rad(cal["zoom"]["target_rotation_deg"]))/cal["target"]
    tilts = np.arange(1, 4)[:, None]*receipt["illumination_alpha95_mrad"]/3000.
    cone = np.tan(tilts)*np.exp(2j*np.pi*np.arange(16)/16)
    offsets = np.r_[0., cone.ravel()]
    states = np.empty((len(obj), len(offsets), 4))
    states[:, :, 0], states[:, :, 1] = obj.real[:, None], obj.imag[:, None]
    states[:, :, 2], states[:, :, 3] = offsets.real, offsets.imag
    rays = tr.trace(states.reshape(-1, 4), cal["energy_ev"], keep=0, check_turns=True)
    complete = rays.hit.reshape(len(obj), -1).all(axis=1)
    centre = ideal == 0.
    rel = np.ones(len(obj), complex)
    chief = rays.final_mm[::len(offsets)]
    rel[~centre] = (chief[~centre, 0]+1j*chief[~centre, 1])/ideal[~centre]
    usable = complete & (np.abs(abs(rel)-1.) <= .01) & (np.abs(np.angle(rel, deg=True)) <= .1)
    corners = (abs(ideal.real) == axis[-1]) & (abs(ideal.imag) == axis[-1])
    return dict(grid_points=len(obj), rays_per_point=len(offsets), grid_full_hits=int(complete.sum()),
                grid_usable=int(usable.sum()), corners_full_hits=int(complete[corners].sum()),
                corners_usable=int(usable[corners].sum()), grid_intercepted=int((rays.stop_index >= 0).sum()),
                grid_off_chip=int(((rays.stop_index == -1) & ~rays.hit).sum()))


def run(profile, incident, output):
    report, rays = trial_trace(incident, profile)
    rows = []
    for m in (50000, 100000):
        tr, receipt = solve_projector(profile, report, "imaging", "camera", target=m)
        rows.append(dict(audit(tr, receipt, rays), **square_grid(tr, receipt)))
        print(TARGETS[m], rows[-1], flush=True)
    with output.open("x", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("incident", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    run(profile, args.incident, args.output)
