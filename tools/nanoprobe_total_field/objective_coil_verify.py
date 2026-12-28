"""Independent current and unit check for the P2 magnetic solver in vacuum."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.special import roots_legendre

from temsim.fem.objective_coil import CENTER_MM, response
from temsim.fem.profiles import load_profile, default_fem_profile
from temsim.fem.resources import limit_worker
from temsim.magnetic_materials import MU0

if __package__:
    from .objective_coil_solve import geometry, mesh, solve, extract
else:
    from objective_coil_solve import geometry, mesh, solve, extract


def axis(z, bounds):
    """Direct Biot–Savart integration of one uniform azimuthal ampere-turn."""
    u, w = roots_legendre(64)
    a, b, c, d = bounds
    r = (.5*(c+d)+.5*(d-c)*u)[:, None]
    # Integrate the elementary loop in z analytically, then in r by quadrature.
    def primitive(end):
        return (end-z)/np.hypot(r, end-z)
    return (.25*MU0*1000./(b-a))*(w @ (primitive(b)-primitive(a)))


def check(pitch=.10, padding=1000.):
    sections = geometry(load_profile(default_fem_profile()))
    for piece in sections["iron"].values():
        piece["mu_r"] = 1.
    zr, tri, properties, free = mesh(sections, pitch, padding)
    solution, residuals, turns = solve(zr, tri, properties, free, 8)
    trace = extract(zr, tri, solution)
    a = trace["a_Tm"]
    coeff = np.fft.rfft(np.fft.ifftshift(a, axes=0), axis=0)[:321]*(2./len(a))
    coeff[0] *= .5
    z = np.linspace(-10., 10., 401)
    field = np.array([response(z+CENTER_MM, [0.], s)[1][:, 0] for s in coeff.T])
    expected = np.array([sum(g["turns"]*axis(z, g["zr_bounds_mm"]) for g in sections["series"]),
                         *(axis(z, g) for g in sections["rings_mm"])])
    error = np.max(abs(field-expected), axis=1)/np.max(abs(expected), axis=1)
    if not np.isfinite(error).all() or np.max(error) > .01:
        raise ArithmeticError(f"Check air-core currents, mesh or boundary. Relative errors {error}")
    return dict(schema="objective-coil-vacuum-check-v1", pitch_mm=pitch, padding_mm=padding,
                comparison="All relative permeabilities set to one. Direct finite-section loop field "
                           "against P2 plus the regular vacuum extension, without the column window.",
                start_mm=z[0], end_mm=z[-1], samples=len(z), nodes=len(zr), elements=len(tri),
                relative_residuals=residuals.tolist(), turns=turns, error_over_peak=error.tolist(),
                reference_peaks_T=expected.max(axis=1).tolist(), solved_peaks_T=field.max(axis=1).tolist())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new path")
    limit_worker()
    result = check()
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False)+"\n", encoding="utf8")
    print(result["error_over_peak"])


if __name__ == "__main__":
    main()
