"""Independent m=3 vacuum-bore benchmark for the stencil in bore.cylinder.

The wall potential is cos(3 theta) times a single axial sinusoid, or a
constant along z. Zero endcaps can be placed at the sinusoid's nodes.
There are no iron boundaries, hard edges, or particle trajectories here.
"""

import numpy as np
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_banded
from scipy.special import ive


def _analytic(r, wall, k):
    """Positive amplitudes of (-Br, Btheta) / mu0 for a unit wall potential."""
    if k == 0.:
        return np.column_stack([3*r**2/wall**3]*2)
    # f(r)=I3(kr)/I3(kR), with I3' = (I2 + I4)/2. Cancel large exponentials.
    norm = np.exp(k*(r-wall)) / ive(3, k*wall)
    return np.column_stack((.5*k*(ive(2, k*r)+ive(4, k*r))*norm,
                            3*ive(3, k*r)*norm/r))


def hexapole_stencil(*, intervals=19, wall_mm=2.8800001*19/20,
                     axial_pitch_mm=.25, wavelength_mm=None):
    """Return radial and tangential field amplitudes at each nonzero ring.

    The default wall is the last vacuum-continuation ring. The outermost
    gas-side sample in the installed FEM grid is evaluated separately.
    'analytic' is the continuum reference. 'axial_discrete' retains the
    axial stencil eigenvalue but solves the radial equation exactly.
    Use wavelength_mm=None for the axially uniform solution.
    """
    if (type(intervals) is not int or intervals < 4
            or not np.isfinite(wall_mm) or wall_mm <= 0
            or not np.isfinite(axial_pitch_mm) or axial_pitch_mm <= 0
            or wavelength_mm is not None and (not np.isfinite(wavelength_mm)
                                              or wavelength_mm <= 2*axial_pitch_mm)):
        raise ValueError("Require at least four intervals and a positive, resolved bore grid")
    k = 0. if wavelength_mm is None else 2*np.pi/wavelength_mm
    kh = 2*np.sin(k*axial_pitch_mm/2)/axial_pitch_mm
    h = wall_mm/intervals
    # Dimensionless radial stencil with f(0)=0 and f(R)=1. Solve this
    # one-mode problem independently of the FEM generator's Thomas sweep.
    i = np.arange(1, intervals, dtype=float)
    band = np.zeros((3, len(i)))
    band[0, 1:] = -(1 + .5/i[:-1])
    band[1] = 2 + 9/i**2 + (h*kh)**2
    band[2, :-1] = -(1 - .5/i[1:])
    rhs = np.zeros_like(i)
    rhs[-1] = 1 + .5/i[-1]
    f = np.r_[0., solve_banded((1, 1), band, rhs), 1.]
    r = h*np.arange(1, intervals+1)
    raw = np.column_stack((np.gradient(f, h, edge_order=2)[1:], 3*f[1:]/r))

    # The stencil maps r^3 to h²/r and r to -8/r. Its zero-frequency
    # solution is proportional to r^3+h²r/8. Remove this known factor,
    # preserve the wall value and differentiate r^3 g(r²) analytically.
    g = f[1:] * (1 + h*h/(8*wall_mm**2)) / (r*(r*r + h*h/8))
    dg = CubicSpline(r*r, g)(r*r, 1)
    tangential = 3*r*r*g
    regular = np.column_stack((tangential + 2*r**4*dg, tangential))
    return dict(r_mm=r, raw=raw, regular=regular, analytic=_analytic(r, wall_mm, k),
                axial_discrete=_analytic(r, wall_mm, kh))
