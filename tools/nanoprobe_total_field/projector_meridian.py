"""Independent meridional check for the 300 kV axial pencil.

At zero canonical angular momentum the radial relativistic Hamiltonian
reduces to -sqrt(1-Pr²-(r*k)²), where k is normalized A_phi/r. Integrate
the cubic Bz spline in r² directly. Use a signed radial coordinate across
all conjugates. This bypasses the Cartesian RK4 stages, interpolated flux
derivative and longitudinal step sequence of ProjectorTransport.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
from scipy.constants import c
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline

from temsim.fem import normal_default, projector as pj
from temsim.fem.post_objective import apply_trim
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.resources import limit_worker
from temsim.paths import project_root
from temsim.physics.fei_tip_transport import REST_EV


@njit(cache=True)
def derivative(z, state, knots, dr, coeff, rigidity):
    r, pr, angle = state
    i = min(max(np.searchsorted(knots, z)-1, 0), len(knots)-2)
    j = min(int(abs(r)/dr), coeff.shape[-1]-1)
    dz = z-knots[i]
    ds = r*r-(j*dr)**2
    # Coefficients of the antiderivative from s=0, in descending powers
    # of ds. Horner's recurrence also evaluates its derivative Bz.
    flux = bz = 0.
    for m in range(5):
        term = ((coeff[0, i, m, j]*dz+coeff[1, i, m, j])*dz+coeff[2, i, m, j])*dz+coeff[3, i, m, j]
        bz = bz*ds+flux
        flux = flux*ds+term
    k = .5*rigidity*(flux/(r*r) if r else bz)
    w = np.sqrt(1.-pr*pr-(r*k)**2)
    return np.array([pr/w, -k*(rigidity*bz-k)*r/w, k/w])


def meridian(tracer, settings, *, step_mm):
    z, r, bz = tracer.field_samples
    coeff = CubicSpline(r*r, bz.T, axis=0).antiderivative().c
    coeff = CubicSpline(z, np.moveaxis(coeff, -1, 0), axis=0).c
    energy = settings["energy_ev"]
    rigidity = c*.001/np.sqrt(energy*(energy+2*REST_EV))
    state = np.array([0., np.sin(.030), 0.])
    split = settings["z_mm"]
    result = {}
    for start, stop in ((z[0], split), (split, z[-1])):
        solution = solve_ivp(derivative, (start, stop), state, method="DOP853",
            args=(z, r[1], coeff, rigidity), max_step=step_mm, atol=2.e-15, rtol=5.e-13)
        if not solution.success:
            raise ValueError(solution.message)
        radius = abs(solution.y[0])
        # This pencil must remain inside even the smallest open-beam bore.
        if radius.max() >= min(stop[2] for stop in tracer.geometry.stops):
            raise ValueError("Independent pencil exceeds a bore")
        state = solution.y[:, -1].copy()
        if stop == split:
            kick = sum(k*state[0]**n for k, n in zip(settings["strengths"], (3, 5, 7), strict=True))
            state[1] += kick
            result.update(radius_at_map_mm=float(abs(state[0])), kick_urad=float(kick*1.e6))
    result.update(max_step_mm=step_mm, object_nm=float(abs(state[0])*10.),
                  detector_mm=(state[0]*np.array([np.cos(state[2]), np.sin(state[2])])).tolist())
    return result


def check():
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    config = load_profile(project_root()/"configs/physics/normal_projector_cs.json")
    ol = normal_default.dual_gap_drives(profile)["objective_lens/physical-pack-4"]
    geometry = pj.projector_geometry(profile, "camera")
    field = apply_trim(pj.projector_field(profile, geometry.detector_z_mm), ol)
    sol = pj.calibrate(field, geometry, "imaging", target=100000., objective_a=ol,
                       drives=config["branches"][0]["drives_A"])
    outputs = []
    settings = config["cs_corrector"]
    for sub in (2, 4, 8, 16):
        tr = pj.ProjectorTransport(field, geometry, sol.currents_a, subdivide=2, ol_substeps=sub, corrector=settings)
        ray = tr.trace([[0., 0., np.sin(.030), 0.]], sol.energy_ev, canonical=True, keep=0)
        if not ray.hit.all():
            raise ValueError("Missing camera hit")
        outputs.append(dict(ol_substeps=sub, object_nm=float(np.linalg.norm(ray.final_mm)*10.),
                            detector_mm=ray.final_mm[0].tolist()))
        print(outputs[-1], flush=True)
    independent = []
    for h in (.10, .05):
        independent.append(meridian(tr, settings, step_mm=h))
        print(independent[-1], flush=True)
    return dict(schema="normal-b-meridional-check-v1", voltage_V=sol.energy_ev,
                physical_mrad=30., cartesian=outputs, meridional=independent,
                scope="Same field samples and strengths. Different radial interpolation, "
                      "state representation and axial integration. No refitting.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    data = check()
    with args.output.open("x", encoding="utf8") as fp:
        json.dump(data, fp, indent=2, allow_nan=False)
        fp.write("\n")


if __name__ == "__main__":
    main()
