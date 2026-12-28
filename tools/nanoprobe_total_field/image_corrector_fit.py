"""Recover the two imaging winding currents and HP2 orientation from approximate seeds.

Rebuild the commissioned relay from its round currents. Fit both transverse
coordinates at four radii and nine azimuths in one threefold sector. All
excitations stay fixed for validation on other angles and energies.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

from temsim.fem import image_column, projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.resources import limit_worker


def rays(tracer, cal, u, azimuth, energy, origin=0j, *, keep=0):
    """Measure signed object errors (nm) or detector errors (um) in the local polar frame."""
    u, theta, energy, origin = np.broadcast_arrays(u, azimuth, energy, origin)
    incident = u*np.exp(1j*theta)
    state = np.column_stack([v.ravel() for v in
                             (origin.real*1.e-6, origin.imag*1.e-6, incident.real, incident.imag)])
    traced = tracer.trace(state, energy.ravel(), canonical=True, keep=keep)
    if not traced.hit.all():
        raise ValueError(f"Intercepted {np.sum(~traced.hit)} of {len(state)} validation pencils")
    x, y = traced.final_mm.T
    xy = (x+1j*y).reshape(u.shape)*np.exp(-1j*cal["rotation_rad"])
    delta = xy-cal["a"]*origin*1.e-6
    if cal["mode"] == "imaging":
        result = 1.e6*delta/cal["a"]
    else:
        result = 1.e3*(delta-cal["b_mm"]*incident)
    return result*np.exp(-1j*theta), traced


def distribution(tracer, cal, scale=1.):
    """Re-evaluate the FEM field, keeping only unit-current samples in the fit closure."""
    insert = deepcopy(cal["image_corrector"])
    if tracer.cs_index >= 0 or cal["mode"] != "imaging":
        raise ValueError("Require a distributed imaging corrector")
    insert["mesh_scale"] = scale
    insert["currents_a"].update(HP1=1., HP2=1.)
    z = tracer.z
    nodes = np.sort(np.r_[z, .5*(z[:-1]+z[1:])])
    basis = image_column.hex_samples(nodes, insert)
    subsets = [np.flatnonzero(basis[:, 0] == j) for j in (1, 2)]

    def install(x):
        for j, subset in enumerate(subsets):
            tracer.hexes[subset, 3:] = basis[subset, 3:]*x[j]
        tracer.hexes[subsets[1], 1:3] = np.cos(3*x[2]), np.sin(3*x[2])
    return install


def fit(tracer, cal, *, scale=1., initial=(4.57, 1.47, .103)):
    apply = distribution(tracer, cal, scale)
    angle = np.arange(9)*2*np.pi/27
    u = np.sin([.015, .021, .026, .030])[:, None]
    weight = np.array([.15, .30, .40, 1.])[:, None]

    def residual(x):
        apply(x)
        e, _ = rays(tracer, cal, u, angle, cal["energy_ev"])
        return (e*weight).ravel().view(float)

    result = least_squares(residual, initial, xtol=2.e-10, max_nfev=15)
    if not result.success or not np.isfinite(result.x).all():
        raise ValueError("Imaging winding refinement did not converge")
    apply(result.x)
    return dict(mesh_scale=scale, HP1_A=float(result.x[0]), HP2_A=float(result.x[1]),
                HP2_rad=float(result.x[2]), evaluations=result.nfev, weighted_cost_nm2=result.cost)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("--scale", type=float, default=1.)
    args = parser.parse_args()
    limit_worker()
    profile = load_profile(default_fem_profile())
    report, _ = pj.trial_trace(args.illumination, profile)
    tracer, record = pj.solve_projector(profile, report, "imaging", "camera", original_insert=True)
    print(json.dumps(fit(tracer, record["calibration"], scale=args.scale), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
