"""Fit the downstream objective harmonics and isolate their contribution at 300 kV.

Recompute the lens field from the installed inputs. The comparison deliberately
leaves the projection-side spherical corrector off to measure the round field
alone. Keep both elements of the angular transfer column at the OL exit.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline
from scipy.linalg import null_space
from scipy.optimize import minimize
from scipy.special import i0

from temsim.fem import normal_default, post_objective as trim, projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile, validate_active_fem_profile
from temsim.fem.projector_calibration import _integrate, _strength, calibrate
from temsim.fem.resources import limit_worker
from temsim.physics.fei_tip_transport import REST_EV


ENERGY_EV = 300000.
WALL_NORM_T = 2.5


def expansion():
    """Remove the untapered on-axis value and curvature at both end faces.

    Normalize each independent coordinate at the bore radius to penalize
    high longitudinal frequencies which grow very quickly towards the wall.
    """
    n = np.arange(len(trim.COEFFICIENTS_T))
    k = np.pi*n/trim.LENGTH_MM
    scale = i0(k*trim.RADIUS_MM)
    constraints = np.array([k**j*(-1.)**(n*face) for face in (0, 1) for j in (0, 2)])
    return null_space(constraints/scale)/scale[:, None]


def response(z, r, base, corrections):
    """Return B, D and the cubic on-axis displacement coefficient in mm.

    For the linear radial trajectory R=B, P=D and s=r² write
    k(s)=e*A_phi/(p*r). The cubic displacement at an image divided by
    its signed magnification is the integral of the fourth-degree
    Hamiltonian times four. This follows by varying the nonlinear equations
    about R,P and contracting with the linear symplectic solution. The
    integrated value is a search proxy, checked by a full finite ray trace.
    """
    factor = c*.001/np.sqrt(ENERGY_EV*(ENERGY_EV+2.*REST_EV))
    h = np.diff(z)
    mid = z[1:]-.5*h
    group = np.concatenate((base[:, :, None], corrections), axis=2)
    axis = group[:, 0, :]*factor*.5
    spline = CubicSpline(z, axis, axis=0)
    lo = spline(mid-h*np.sqrt(3.)/6.)
    hi = spline(mid+h*np.sqrt(3.)/6.)
    derivative = .25*factor*CubicSpline(r*r, group, axis=1)(0., 1)
    path = np.empty((len(h), 4))

    def evaluate(x):
        v = np.r_[1., x]
        _, b, _, d = _integrate(h, *_strength(lo @ v, hi @ v), 1., path)
        k = axis[1:] @ v
        dk = derivative[1:] @ v
        radius, slope = path[:, 1], path[:, 3]
        density = .5*(slope*slope+k*k*radius*radius)**2+4.*k*dk*radius**4
        cs = np.sum(density*h)+.25*h[0]
        return np.array([b, d, cs])

    return evaluate


def fit(field):
    # Include field-free drift past the hard edge so the absolute end
    # coordinate can vary without moving the B,D constraints into the fringe.
    z = field.z_mm[:256]-field.z_mm[0]
    r = field.radii_mm[:13]
    base = field.bz_t_per_a_r[:256, :13, 0]*trim.CURRENT_A
    if z[-1] <= trim.LENGTH_MM or r[-1] < trim.RADIUS_MM:
        raise ValueError("Use the nominal 0.05 mm projector grid")
    basis = expansion()
    harmonics = trim.modes(z, r)
    evaluate = response(z, r, base, harmonics @ basis)
    start = np.zeros(basis.shape[1])
    initial = evaluate(start)
    result = minimize(lambda x: evaluate(x)[2], start, method="SLSQP",
                      constraints=[dict(type="eq", fun=lambda x: (evaluate(x)-initial)[:2]),
                                   dict(type="ineq", fun=lambda x: WALL_NORM_T**2-x @ x)],
                      options=dict(ftol=1.e-11, maxiter=400))
    fitted = basis @ result.x
    selected = np.asarray(trim.COEFFICIENTS_T)
    test = response(z, r, base, harmonics)
    final = test(selected)
    candidate = test(fitted)
    if (not result.success or abs(np.linalg.norm(result.x)-WALL_NORM_T) > 1.e-5
            or np.max(abs((candidate-initial)[:2])) > 1.e-8 or np.max(abs((final-initial)[:2])) > 1.e-8
            or abs(candidate[2]-final[2]) > 2.e-6 or final[2] >= initial[2]):
        raise ValueError(f"Objective trim fit could not be reproduced ({result.message})")
    return dict(z_end_from_sample_mm=float(z[-1]), wall_harmonic_norm_limit_T=WALL_NORM_T,
                field_order=["B_mm", "D", "third_order_object_coefficient_mm"],
                base=initial.tolist(), refit=candidate.tolist(), selected=final.tolist(),
                refit_coefficients_T=fitted.tolist(), iterations=result.nit,
                axis_refit_max_difference_T=float(np.max(abs(harmonics[:, 0] @ (fitted-selected)))))


def check(field, geometry, drives):
    solution = calibrate(field, geometry, "imaging", objective_a=trim.CURRENT_A,
                         energy_ev=ENERGY_EV, target=100000., drives=drives)
    tracer = pj.ProjectorTransport(field, geometry, solution.currents_a, subdivide=2)
    validation = pj.verify_projector(tracer, solution)
    angles = np.array([np.sin(.03), .03])
    states = np.zeros((2, 4))
    states[:, 2] = angles
    rays = tracer.trace(states, ENERGY_EV, canonical=True, keep=0)
    images = solution.intermediate_planes()["images"]
    if not rays.hit.all() or len(images) != 4:
        raise ValueError("Objective trim changed target transmission or image count")
    radius = np.linalg.norm(rays.final_mm, axis=1)*1.e6/abs(solution.a[-1])
    return dict(calibration=solution.report(), lab_validation=validation,
                physical_30_nm=float(radius[0]), canonical_30_nm=float(radius[1]))


def calculate(directory):
    profile = load_profile(default_fem_profile())
    validate_active_fem_profile(profile)
    report, _ = pj.trial_trace(directory, profile)
    if (report["illumination"]["geometry"] != normal_default.DUAL_GAP
            or not normal_default.matches_relay(report, profile)
            or pj.objective_current(profile, report) != trim.CURRENT_A):
        raise ValueError("Use the current Normal B illumination")
    geometry = pj.projector_geometry(profile, "camera")
    field = pj.projector_field(profile, geometry.detector_z_mm)
    drives = pj.normal_projection_drives(profile, report, "imaging", "camera",
                                         100000., trim.CURRENT_A, ENERGY_EV, previous=True)
    if not drives:
        raise ValueError("The Normal B imaging drives are required")
    shaped = trim.apply_trim(field, trim.CURRENT_A)
    search = fit(field)
    plain = check(field, geometry, drives)
    corrected = check(shaped, geometry, drives)
    if corrected["physical_30_nm"] >= plain["physical_30_nm"]:
        raise ValueError("The trim does not lower the finite-angle error")
    return dict(schema="normal-b-post-objective-fit-v1", field_sha256=report["field_sha256"],
                landings_sha256=report["landings_sha256"], energy_eV=ENERGY_EV,
                post_objective=shaped.meta["post_objective"], fit=search,
                before=plain, trim_only=corrected,
                scope="Fixed incident objective and specimen field. Isolated field shaping "
                      "without any projection-side spherical correction.")


def trim_components(z, r):
    """Continuous delta Bz and Br (tesla), at local distances in mm.

    Reconstruct A_phi for every mode, including its k=0 limit. Taking
    minus its axial derivative gives the radial field in both tapers.
    """
    from scipy.special import betainc, i1
    k = np.pi*np.arange(len(trim.COEFFICIENTS_T))/trim.LENGTH_MM
    x = np.clip(np.minimum(z, trim.LENGTH_MM-z)/trim.TRANSITION_MM, 0., 1.)
    w = betainc(6, 6, x)
    gradient = 2772.*(x*(1.-x))**5*np.sign(trim.LENGTH_MM-2.*z)/trim.TRANSITION_MM
    radial = i1(np.outer(r, k))
    potential = radial.copy()
    potential[:, 0] = .5*r
    potential[:, 1:] /= k[1:]
    amp = np.asarray(trim.COEFFICIENTS_T)
    br = (np.sin(np.outer(z, k))*amp*w[:, None]) @ radial.T
    br -= (np.cos(np.outer(z, k))*amp*gradient[:, None]) @ potential.T
    return trim.modes(z, r) @ amp, br


def map_trim(path):
    """Show the incremental field to the edge of the bore."""
    from matplotlib.colors import AsinhNorm
    from matplotlib.figure import Figure
    z = np.linspace(0., trim.LENGTH_MM, 1001)
    r = np.linspace(0., trim.RADIUS_MM, 241)
    bz, br = trim_components(z, r)
    fig = Figure(figsize=(10, 6.8), layout="constrained")
    axes = fig.subplots(2, 1, sharex=True)
    fig.suptitle("Objective trim   /   Modelled field change in the bore",
                 fontweight="bold", fontsize=15)
    for ax, values, label in zip(axes, (bz, br), ("Axial", "Radial"), strict=True):
        im = ax.pcolormesh(z, r, values.T, cmap="RdBu_r", shading="auto",
                           norm=AsinhNorm(linear_width=.015, vmin=-4.4, vmax=4.4))
        ax.set(xlim=(0., z[-1]), ylim=(0., r[-1]), ylabel="Radius (mm)")
        ax.set_title(label+" component (T)", loc="left", fontsize=11)
        for x in (trim.TRANSITION_MM, trim.LENGTH_MM-trim.TRANSITION_MM):
            ax.axvline(x, linestyle="--", color="#343a40", lw=.9)
    axes[-1].set_xlabel("Distance from specimen (mm)")
    bar = fig.colorbar(im, ax=axes, label="Field change (T)   ·   asinh scale")
    bar.set_ticks([-4., -1., -.1, -.01, 0., .01, .1, 1., 4.])
    bar.set_ticklabels(["−4", "−1", "−0.1", "−0.01", "0", "0.01", "0.1", "1", "4"])
    fig.savefig(path, dpi=150)
    return dict(shape_zr=[len(z), len(r)], max_abs_delta_bz_T=float(abs(bz).max()),
                max_abs_delta_br_T=float(abs(br).max()),
                max_delta_magnitude_T=float(np.hypot(br, bz).max()),
                scope="Analytic trim increment only, including the gradient of the flux tapers. "
                      "The vertical dashed lines bound the untapered harmonic region.")


def plot(data, path):
    from matplotlib.figure import Figure
    params = data["post_objective"]
    z = np.asarray(params["z_mm"])-params["z_mm"][0]
    before, after = np.asarray(params["before_t"]), np.asarray(params["after_t"])
    fig = Figure(figsize=(10, 6.3), layout="constrained")
    top, bottom = fig.subplots(2, 1, sharex=True)
    top.plot(z, before, color="#687787", lw=3, label="Reflected FEM objective")
    top.plot(z, after, color="#007a78", lw=2, linestyle="--", label="With harmonic trim")
    top.set_ylabel("Axial field (T)")
    top.legend(frameon=False)
    top.set_title("Normal B   /   Post-specimen objective field at 300 kV",
                  fontweight="bold", loc="left")
    bottom.plot(z, (after-before)*1000., color="#773e98", lw=2)
    bottom.set(xlabel="Distance from specimen (mm)", ylabel="Axial trim (mT)")
    bottom.axhline(0., color="#687787", linewidth=.8)
    for ax in (top, bottom):
        ax.set_xlim(0., trim.LENGTH_MM)
        ax.grid(alpha=.2)
        for a, b in ((0., trim.TRANSITION_MM), (trim.LENGTH_MM-trim.TRANSITION_MM, trim.LENGTH_MM)):
            ax.axvspan(a, b, color="#8396aa", alpha=.10)
    fig.savefig(path, dpi=150)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("illumination", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    limit_worker()
    result = calculate(args.illumination)
    args.output.mkdir(parents=True, exist_ok=False)
    result["trim_map"] = map_trim(args.output/"trim.png")
    (args.output/"fit.json").write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    plot(result, args.output/"field.png")
    print("Object displacement at 30 mrad (nm)", result["before"]["physical_30_nm"],
          result["trim_only"]["physical_30_nm"])


if __name__ == "__main__":
    main()
