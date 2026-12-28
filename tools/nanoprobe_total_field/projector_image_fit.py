"""Fit four intermediate specimen images at 100,000x with fixed Normal B illumination.

The clearance is measured along z from each image to the nearer neighbouring
field peak. Solve the full family, then select the smallest 30 mrad object
displacement among branches meeting the requested minimum clearance.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import root

from temsim.fem import normal_default, projector as pj, projector_calibration as ca
from temsim.fem.profiles import default_fem_profile, input_file, load_profile, validate_active_fem_profile
from temsim.fem.resources import limit_worker

if __package__:
    from .projector_planes import trace_pencils
else:
    from projector_planes import trace_pencils


MAGNIFICATION = -100000.
# Approximate DL, IL, P1, P2 starting currents (A) on the four-image branch.
SEEDS = {
    6.05: (8.33, 12.85, 11.19, 11.87),
    8.05: (8.35, 11.06, 11.98, 10.71),
    10.05: (8.36, 10.05, 13.40, 9.18),
    12.05: (8.38, 9.11, 14.94, 8.56),
}


def _angular_block(z, target, path, start):
    """Hermite interpolation of B using dB/dz = D, with a local path origin."""
    j = np.searchsorted(z, target)-1
    h = z[j+1]-z[j]
    a = (target-z[j])/h
    b, d = path[j-start:j-start+2, [1, 3]].T
    return ((1-3*a*a+2*a**3)*b[0]+(3*a*a-2*a**3)*b[1]
            +h*(a*(a-1)**2*d[0]+a*a*(a-1)*d[1]))


def fit(nodes, objective_a, peaks, gap_mm):
    """Match the forward (0,1) and backward (0,1/M) rays between IL and P1.

    The unit determinant fixes A=M at B=0. Imposing two further zeros
    upstream of the IL and P2 peaks determines all four currents. Matching
    inside the column avoids amplifying residuals through the final relay.
    """
    z, h, u, v, _ = nodes
    x, y = peaks["IL"]-gap_mm, peaks["P2"]-gap_mm
    k = np.searchsorted(z, .5*(peaks["IL"]+peaks["P1"]))
    if not z[0] < x < z[k] < y < z[-1]:
        raise ValueError("Projection targets lie outside their integration domains")
    left = np.empty((k, 4))
    right = np.empty((len(h)-k, 4))

    def residual(current):
        amps = np.r_[objective_a, current]
        f, g = ca._strength(u @ amps, v @ amps)
        ca._integrate(h[:k], f[:k], g[:k], 1., left)
        ca._integrate(-h[k:][::-1], g[k:][::-1], f[k:][::-1], 1., right)
        diff = left[-1, [1, 3]]-right[-1, [1, 3]]/MAGNIFICATION
        # Scale the direction mismatch by a representative 100 mm drift.
        return np.array([diff[0], 100*diff[1], _angular_block(z, x, left, 1),
                         _angular_block(z, y, right[::-1], k)/MAGNIFICATION])

    sol = root(residual, SEEDS[gap_mm], method="hybr", options=dict(xtol=2.e-12, maxfev=100))
    if not np.linalg.norm(sol.fun) < 1.e-9:
        raise ValueError(f"No conjugate match at {gap_mm:g} mm clearance")
    drives = dict(zip(("DL", "IL", "P1", "P2"), sol.x, strict=True))
    return ca.refine_branch(nodes, "imaging", abs(MAGNIFICATION), objective_a, drives)


def check_spacing(peaks, images, gap_mm):
    """Require one real specimen conjugate in each of the four intervals."""
    centres = np.array([peaks[name] for name in ("OL", "DL", "IL", "P1", "P2")])
    if len(images) != 4:
        raise ValueError("Expected four intermediate images")
    roots = np.array([image["z_mm"] for image in images])
    margin = np.minimum(roots-centres[:-1], centres[1:]-roots)
    if not np.all(margin >= gap_mm-1.e-5):
        raise ValueError("Intermediate image outside its interval or too close to a field peak")
    return margin.tolist()


def evaluate(field, geometry, energy, nodes, objective_a, gap_mm):
    peaks = field.meta["peak_z_mm"]
    amps = fit(nodes, objective_a, peaks, gap_mm)
    sol = ca.validate_setting(field, geometry, "imaging", abs(MAGNIFICATION), energy, amps, nodes)
    if sol.a[-1] >= 0. or sol.currents_a["OL"] != objective_a:
        raise ValueError("Unexpected image parity or objective change")
    images = sol.intermediate_planes()["images"]
    margins = check_spacing(peaks, images, gap_mm)
    tracer = pj.ProjectorTransport(field, geometry, sol.currents_a, subdivide=2)
    verified = pj.verify_projector(tracer, sol)
    pencils = trace_pencils(tracer, sol.report())
    return dict(gap_mm=gap_mm, currents_a=sol.currents_a, images=images, clearances_mm=margins,
                validation=verified, pencils=pencils,
                object_radius_30mrad_nm=pencils[-1]["equivalent_object_radius_nm"])


def search(directory, gap_mm):
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    report, _ = pj.trial_trace(directory, profile)
    if (report["illumination"]["geometry"] != normal_default.DUAL_GAP
            or not normal_default.matches_relay(report, profile)):
        raise ValueError("Supply a fresh Normal B trace with the installed illumination")
    ol = pj.objective_current(profile, report)
    geometry = pj.projector_geometry(profile, "camera")
    energy = load_profile(input_file(profile, "electrodes"))["request"]["high_tension_v"]
    field = pj.projector_field(profile, geometry.detector_z_mm)
    nodes = ca._nodes(field, geometry, energy)
    rows = [evaluate(field, geometry, energy, nodes, ol, gap) for gap in SEEDS]
    best = min((row for row in rows if row["gap_mm"] >= gap_mm),
               key=lambda row: row["object_radius_30mrad_nm"])
    return dict(schema="normal-b-imaging-search-v1", incident_sha256=report["field_sha256"],
                incident_landings_sha256=report["landings_sha256"], energy_ev=energy,
                signed_magnification=MAGNIFICATION, peak_z_mm=field.meta["peak_z_mm"],
                minimum_clearance_mm=gap_mm, selected_gap_mm=best["gap_mm"], candidates=rows,
                scope="One local imaging branch. Distances refer to lens field peaks. "
                      "The 30 mrad test uses canonical transverse momentum divided by p = 0.030.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path, help="Fresh Normal B replay directory")
    parser.add_argument("output", type=Path, help="New JSON file")
    parser.add_argument("--gap-mm", type=float, choices=SEEDS, default=8.05,
                        help="Minimum image clearance from adjacent lens field peaks")
    args = parser.parse_args(argv)
    limit_worker()
    data = search(args.illumination, args.gap_mm)
    with args.output.open("x", encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
        f.write("\n")
    for row in data["candidates"]:
        print(row["gap_mm"], row["object_radius_30mrad_nm"])
    print("Selected image clearance (mm)", data["selected_gap_mm"])


if __name__ == "__main__":
    main()
