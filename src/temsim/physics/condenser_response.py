"""Paraxial round-lens response on a constant-energy, field-free-ended segment."""

import numpy as np
from scipy.constants import c, e, m_e
from scipy.interpolate import CubicSpline


def _transport(z, k):
    """Fundamental matrices in the Larmor frame for y'' + k(z)^2 y = 0.

    Each midpoint field is integrated as a constant over its own interval.
    The sinc form has the drift limit even where the net field vanishes.
    """
    h = np.diff(z)
    phase = k*h
    if np.max(abs(phase)) >= np.pi/2:
        raise ValueError("Subdivide the axial grid to resolve the paraxial focus")
    a = np.cos(phase)
    # Cubic-spline tails can be subnormal in field-free regions. Avoid
    # dividing tiny complex numbers while differentiating through zero.
    sinc = 1 - phase**2/6 + phase**4/120
    np.divide(np.sin(phase), phase, out=sinc, where=abs(phase) > 1.e-4)
    b = h*sinc
    elements = np.stack((a, b, -k*k*b, a), axis=-1).reshape(-1, 2, 2)
    maps = np.empty((len(z), 2, 2), dtype=elements.dtype)
    maps[0] = np.eye(2)
    for i, element in enumerate(elements):
        maps[i+1] = element @ maps[i]
    return maps


def _crossings_mm(z, height):
    """All isolated internal sign changes, counting an exact grid zero once."""
    live = np.flatnonzero(height)
    i, j = live[:-1], live[1:]
    changes = np.signbit(height[i]) != np.signbit(height[j])
    i, j = i[changes], j[changes]
    return (1000*(z[i] - (z[j]-z[i])*height[i]/(height[j]-height[i]))).tolist()


def paraxial_response(z_m, nominal_t, responses_t_per_a, energy_ev, *, step_a=.05, subdivisions=2):
    """Compare C1 and C2 using two independent launch conditions at the gun exit.

    The first row [A,B/L] maps [r, L*dr/dz] onto the C2 aperture plane.
    A=0 focuses a collimated input, B=0 images a point in the launch plane.
    Neither pencil represents the actual gun crossover. L is the segment
    length, so the two coefficients and input scalings are dimensionally alike.
    """
    z, field, basis = (np.asarray(a, dtype=float) for a in (z_m, nominal_t, responses_t_per_a))
    if (z.ndim != 1 or z.size < 2 or field.shape != z.shape or basis.shape != (2, len(z))
            or not all(np.isfinite(a).all() for a in (z, field, basis)) or np.any(np.diff(z) <= 0)
            or not np.isfinite(energy_ev) or energy_ev <= 0 or not np.isfinite(step_a) or step_a <= 0
            or type(subdivisions) is not int or subdivisions < 1):
        raise ValueError("Expected increasing z, two axial responses, positive energy and positive steps")
    length = z[-1] - z[0]
    nodes = np.r_[np.linspace(z[:-1], z[1:], subdivisions, endpoint=False).T.ravel(), z[-1]]
    mid = (nodes[:-1]+nodes[1:])*.5
    factor = c / (2*np.sqrt(energy_ev*(energy_ev + 2*m_e*c*c/e)))
    k, c1, c2 = factor*CubicSpline(z, np.vstack((field, basis)), axis=1)(mid)

    def measure(delta_c1, delta_c2):
        maps = _transport(nodes, k+delta_c1*c1+delta_c2*c2)
        return dict(delta_A=[delta_c1, delta_c2], aperture_row=(maps[-1, 0]/[1., length]).tolist(),
                    collimated_focus_mm=_crossings_mm(nodes, maps[:, 0, 0]),
                    gun_exit_image_mm=_crossings_mm(nodes, maps[:, 0, 1]))

    # A complex step differentiates the continuous transfer coefficients.
    # Image counts and interpolated root positions never enter the derivative.
    eps = 1.e-8
    jac = np.column_stack([_transport(nodes, k+1j*eps*response)[-1, 0].imag/eps
                           for response in (c1, c2)])
    jac[1] /= length
    s = np.linalg.svd(jac, compute_uv=False)
    condition = float(s[0]/s[1]) if s[1] > 2*np.finfo(float).eps*s[0] else None
    report = dict(length_m=float(length), energy_eV=float(energy_ev), subdivisions=subdivisions,
                  nominal=measure(0., 0.), jacobian_per_A=jac.tolist(), singular_values_per_A=s.tolist(),
                  condition_number=condition, compensation=None,
                  perturbations=[measure(*delta) for v in (-step_a, step_a) for delta in ((v, 0.), (0., v))])
    if np.all(np.linalg.norm(jac, axis=0) > 0):
        # Project the C2 column onto C1 to cancel as much of the incremental
        # aperture response as possible. Check that direction at a finite step.
        ratio = -float((jac[:, 0] @ jac[:, 1]) / (jac[:, 0] @ jac[:, 0]))
        residual = np.linalg.norm(jac[:, 1]+ratio*jac[:, 0])/np.linalg.norm(jac[:, 1])
        report["compensation"] = dict(c1_A_per_c2_A=ratio, residual_fraction=float(residual),
                                      trial=measure(step_a*ratio, step_a))
    return report
