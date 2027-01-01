"""Compare object-space differential C5 from two stationary Ideal Coil GUI requests.

This independent field calculation expands the signed meridional ray in
mechanical launch angle about zero. A finite-angle camera fit also depends
on the selected tilts, the fixed defocus term and omitted higher orders.
"""
import argparse
import json
from pathlib import Path

from numba import njit
import numpy as np
from scipy.interpolate import make_interp_spline

from tools.nanoprobe_total_field.coil_spherical_field import profile
from tools.nanoprobe_total_field.diagnose_coil_waists import larmor_factor


@njit(cache=True)
def angular_terms(k, dd, fourth, spacing, cuts, theta, length):
    """Integrate the third and fifth order angular Wronskians in mm.

    The zero-canonical-angular-momentum Hamiltonian is -sqrt(1-p²-A²),
    with A = k r - k'' r³/8 + k'''' r⁵/192. Here k = e Bz / (2 P).
    The initial radial momentum is sin(angle). Track the first-order ray
    (r,p) and its cubic coefficients (u,v) in that angle. For each odd
    order j the Wronskian r_j p - p_j r equals r_j/M at the conjugate.
    Its derivative eliminates the unknown order-j linear transport.

    A single pass uses one interval. For a design search, the supplied
    phases join normalized paraxial solutions at the matching stations.
    """
    r, p = 0., 1.
    u, v = 0., -1./6.
    c3, c5, rotation = 0., 0., 0.
    for j in range(len(theta)):
        if j:
            amplitude = np.hypot(r/length, p)
            r = amplitude*length*np.sin(theta[j])
            p = amplitude*np.cos(theta[j])
        for i in range(cuts[j], cuts[j+1]):
            q, h = k[i], spacing[i]
            a, b = q*q, q*dd[i]
            beta = q*fourth[i]/32. + 3.*dd[i]**2/64.
            # Advance homogeneously to the midpoint, apply the cubic
            # forcing there, then complete the symmetric cell.
            c, s = np.cos(.5*q*h), np.sin(.5*q*h)
            t = s/q if q else .5*h
            r, p = c*r+t*p, c*p-q*s*r
            u, v = c*u+t*v, c*v-q*s*u
            x = p*p+a*r*r
            c3 += .5*h*(x*x-b*r**4)
            c5 += h*(1.5*x*(p*v+a*r*u)-1.5*b*r**3*u
                     + .375*x*(x*x-b*r**4) + beta*r**6)
            rotation += h*(.5*q*x-dd[i]*r*r/8.)
            u += .5*h*x*p
            v += .5*h*r*(b*r*r-a*x)
            r, p = c*r+t*p, c*p-q*s*r
            u, v = c*u+t*v, c*v-q*s*u
    return c3, c5, c3*rotation


def differential(z, k):
    """Differentiate the measured axial profile and integrate at its cell centres."""
    z, k = np.asarray(z, float), np.asarray(k, float)
    if (z.ndim != 1 or z.shape != k.shape or len(z) < 6 or
            not np.isfinite([z, k]).all() or np.any(np.diff(z) <= 0.)):
        raise ValueError("Expected at least six increasing, finite field samples")
    spline = make_interp_spline(z, k, k=5)
    mid = .5*(z[:-1]+z[1:])
    result = angular_terms(spline(mid), spline(mid, 2), spline(mid, 4), np.diff(z),
                           np.array([0, len(mid)]), np.zeros(1), 1.)
    if not np.isfinite(result).all():
        raise ValueError("Non-finite differential aberration")
    return dict(c3_mm=result[0], c5_radial_mm=result[1], c5_tangential_mm=result[2],
                c5_norm_mm=float(np.hypot(result[1], result[2])))


def measure(path):
    # Reuse geometry, excitation, axial alignment and camera conjugacy checks.
    info, (_, _, total, z, _, _) = profile(path)
    terms = differential(z, total[-len(z):]*larmor_factor(300.))
    if abs(info["integral_c3_mm"]-terms["c3_mm"]) > .01:
        raise ValueError("Differential integration disagrees with the independent C3 integral")
    return dict(terms, request_sha256=info["request_sha256"], illumination=info["illumination"],
                windings=info["windings"], integral_c3_mm=info["integral_c3_mm"],
                camera_angular_response_mm=info["camera_angular_response_mm"])


def compare(baseline, active):
    if baseline["illumination"] != active["illumination"]:
        raise ValueError("The illumination modes must match")
    if baseline["windings"].keys() != active["windings"].keys():
        raise ValueError("The winding sets must match")
    for key, old in baseline["windings"].items():
        for prop in ("geometry_sha256", "turns", "source_annuli"):
            if active["windings"][key][prop] != old[prop]:
                raise ValueError(f"{key} changed {prop}")
    reductions = {}
    for term in ("c3_mm", "c5_radial_mm", "c5_tangential_mm", "c5_norm_mm"):
        before, after = abs(baseline[term]), abs(active[term])
        reductions[term] = 100.*(1.-after/before) if before else None
    return dict(baseline=baseline, active=active, reduction_in_magnitude_percent=reductions,
                definition="Differential coefficients of object-space displacement in mechanical "
                           "angle (radians) at the imaging conjugate. The 0.05 mm axial field "
                           "samples use quintic spline derivatives and midpoint quadrature.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--baseline-request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.resolve() in (args.request.resolve(), args.baseline_request.resolve()):
        raise ValueError("Choose an output separate from the input requests")
    report = compare(measure(args.baseline_request), measure(args.request))
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print("Radial differential C5 (mm)", report["baseline"]["c5_radial_mm"], report["active"]["c5_radial_mm"])


if __name__ == "__main__":
    main()
