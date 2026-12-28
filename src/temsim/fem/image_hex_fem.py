"""Finite 3-D magnetic circuit of one projection hexapole.

Cylinder Q1 finite elements use the full r, theta, z dependence. Solve
div(mu*(H_source - grad(psi))) = 0. The radial winding function H_source
has curl equal to the closed current density around each radial leg.
Symmetry planes bound a 30-degree sector and half the axial length.
Lengths are in mm throughout the weak form, H in A/mm and psi in A.
"""
from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.sparse import diags, kron
from scipy.sparse.linalg import splu
from scipy.special import ive

from temsim.magnetic_materials import MU0
from temsim.paths import project_root


def design():
    data = json.loads((project_root()/"configs/physics/image_hex.json").read_text("utf8"))
    a, b = data["winding_radius_mm"]
    c, d = data["winding_side_deg"]
    e, f = data["winding_end_mm"]
    if (data["schema"] != "image-hexapole-3d-v1" or data["pole_count"] != 6
            or not 2.88 < data["tip_radius_mm"] < a < b < data["return_inner_mm"] < data["return_outer_mm"]
            or not 0 < data["pole_half_angle_deg"] < c < d < 30.
            or not 0 < data["pole_half_length_mm"] < e < f < data["endcap_start_mm"] < data["endcap_stop_mm"]
            or not data["turns_per_pole"] > 0 or not data["relative_permeability"] > 1):
        raise ValueError("Invalid projection hexapole geometry or excitation")
    return data


def _grid(cuts, widths, scale, outer=None):
    values = []
    for start, stop, step in zip(cuts[:-1], cuts[1:], widths, strict=True):
        values.extend(np.linspace(start, stop, int(np.ceil(scale*(stop-start)/step))+1)[:-1])
    values.append(cuts[-1])
    if outer is not None:
        # Resolve the fringe first, then grade to the exterior boundary.
        width = .45/scale
        while values[-1]+1.4*width < outer:
            values.append(values[-1]+width)
            width *= 1.+.21/scale
        values.append(outer)
    return np.asarray(values)


def _axes(d, scale, outer):
    ri, ro = d["return_inner_mm"], d["return_outer_mm"]
    r = _grid([0., 1., 2.5, d["tip_radius_mm"], *d["winding_radius_mm"], ri, ro],
              [.5, .5, .5, .8, 2., 1., 2.], scale, outer)
    theta = np.deg2rad(_grid([0., d["pole_half_angle_deg"], *d["winding_side_deg"], 30.],
                             [3., 2., 4., 4.], scale))
    z = _grid([0., d["pole_half_length_mm"], *d["winding_end_mm"], d["endcap_start_mm"],
               d["endcap_stop_mm"]], [.6, .5, .5, .5, .5], scale, outer)
    return r, theta, z


def _operators(axis, interval, radial=False):
    """Piecewise-linear 1-D stiffness, mass and angular metric terms."""
    pts, weights = np.polynomial.legendre.leggauss(5)
    t = .5*(pts+1.)
    h = np.diff(axis)
    x = axis[:-1, None]+h[:, None]*t
    mask = ((x[:, 0] > interval[0]) & (x[:, 0] < interval[1]))
    w = .5*weights*h[:, None]*mask[:, None]
    n = len(axis)

    def tri(a, b, c):
        return diags((b, np.r_[a, 0.]+np.r_[0., c], b), (-1, 0, 1), shape=(n, n), format="csr")

    def mass(q):
        return tri(q @ (1.-t)**2, q @ ((1.-t)*t), q @ t**2)

    a = w*x if radial else w
    k = a.sum(axis=1)/h**2
    return tri(k, -k, k), mass(a), mass(w/x) if radial else None


def _matrix(axes, region):
    (kr, mr, mt), (kt, nt, _), (kz, nz, _) = (
        _operators(a, limits, i == 0) for i, (a, limits) in enumerate(zip(axes, region, strict=True)))
    # Flattened in (r, theta, z) order.
    def tensor(a, b, c):
        return kron(a, kron(b, c, format="csr"), format="csr")
    return tensor(kr, nt, nz)+tensor(mt, kt, nz)+tensor(mr, nt, kz)


def _source(axes, d, region):
    """Load integral for radial Hs. Curl has both axial sides and azimuthal ends."""
    ranges = (d["winding_radius_mm"], np.deg2rad(d["winding_side_deg"]), d["winding_end_mm"])
    factors = []
    for i, (axis, limits, pack) in enumerate(zip(axes, region, ranges, strict=True)):
        a, b = pack
        h = np.diff(axis)
        mid = axis[:-1]+.5*h
        selected = (limits[0] < mid) & (mid < limits[1])
        if i == 0:
            radial = mid*selected*(a < mid)*(mid < b)/(b-a)
            factors.append(np.r_[0., radial]-np.r_[radial, 0.])
        else:
            # Exact products of the compact hat function with each Q1 test.
            val = np.clip((b-axis)/(b-a), 0., 1.)
            u, v = val[:-1], val[1:]
            w = h*selected/6.
            factors.append(np.r_[w*(2*u+v), 0.]+np.r_[0., w*(u+2*v)])
    return d["turns_per_pole"]*np.einsum("i,j,k->ijk", *factors).ravel()


@dataclass(frozen=True)
class HexField:
    r: np.ndarray
    theta: np.ndarray
    z: np.ndarray
    potential: np.ndarray
    relative_residual: float
    unknowns: int

    def harmonic(self, radius, order=3):
        """Cosine amplitude of scalar potential on a vacuum cylinder."""
        if not 0 < radius < design()["tip_radius_mm"] or order < 3 or order % 6 != 3:
            raise ValueError("Select a bore cylinder and an allowed six-pole harmonic")
        values = CubicSpline(self.r, self.potential, axis=0)(radius)
        # Interpolate nodal values with the magnetic reflection symmetries.
        smooth = CubicSpline(self.theta, values, axis=0, bc_type=(
            (1, np.zeros(len(self.z))), (2, np.zeros(len(self.z)))))
        theta = np.linspace(0., np.pi/6., 257)
        return trapezoid(smooth(theta)*np.cos(order*theta[:, None]), theta, axis=0)*12./np.pi

    def bore_components(self, radius, angles, offsets):
        """Return Br, Btheta and Bz (T/A) recovered from the full sector solution.

        Cubic recovery in r and theta uses the even and odd symmetry planes.
        Shape-preserving interpolation in z is local, keeping the far fringe
        independent of high-amplitude interpolation coefficients near the pole.
        The meridian here is aligned with a pole centre, before clocking.
        """
        a = np.asarray(angles)
        u = np.asarray(offsets)
        if (not 0. < radius < design()["tip_radius_mm"] or u.ndim != 1 or a.ndim != 1
                or not np.isfinite(u).all() or not np.isfinite(a).all()
                or np.any(abs(u) >= self.z[-1]) or np.any((a < 0.) | (a > self.theta[-1]))):
            raise ValueError("Select points inside the solved hexapole bore sector")
        by_r = CubicSpline(self.r, self.potential, axis=0)
        bc = (1, np.zeros(len(self.z))), (2, np.zeros(len(self.z)))
        phi = CubicSpline(self.theta, by_r(radius), axis=0, bc_type=bc)
        radial = CubicSpline(self.theta, by_r(radius, 1), axis=0, bc_type=bc)
        x = np.abs(u)
        factor = -1000.*MU0
        br = factor*PchipInterpolator(self.z, radial(a), axis=1)(x)
        bt = factor*PchipInterpolator(self.z, phi(a, 1), axis=1)(x)/radius
        bz = factor*PchipInterpolator(self.z, phi(a), axis=1)(x, 1)*np.sign(u)
        return np.stack((br, bt, bz), axis=-1)

    def profile(self, radius=2.5):
        """Recover the leading regular bore term without noisy axis derivatives.

        Continue the m=3 component inward by solving Laplace's equation
        inside the measurement cylinder. Fourier components in z vary
        as I3(|k| r). The near-axis limit is (|k|r)^3/48. Even reflection
        at z=0 and odd reflection at the exterior enforce the FEM parity.
        """
        amplitude = self.harmonic(radius)
        positive = np.linspace(0., self.z[-1], int(np.ceil(self.z[-1]/.025))+1)
        h = positive[1]
        v = CubicSpline(self.z, amplitude, bc_type=((1, 0.), (2, 0.)))(positive)
        full = np.r_[v[:-1], -v[:0:-1], -v[:-1], v[:0:-1]]
        k = np.fft.rfftfreq(len(full), h)*2.*np.pi
        gain = np.ones_like(k)/radius**3
        gain[1:] = k[1:]**3*np.exp(-k[1:]*radius)/(48.*ive(3, k[1:]*radius))
        g = -3.e3*MU0*np.fft.irfft(np.fft.rfft(full)*gain)[:len(v)]
        keep = positive <= 130.+1.e-9
        z, g = positive[keep], g[keep]
        return np.r_[-z[:0:-1], z], np.r_[g[:0:-1], g]


def solve_hex(scale=1., outer_mm=200., *, shield=True):
    """Solve one finite winding system at +1 A on the positive reference pole."""
    if not .5 <= scale <= 2. or not 150. <= outer_mm <= 3600.:
        raise ValueError("Invalid hexapole mesh resolution or exterior")
    d = design()
    axes = _axes(d, scale, outer_mm)
    r, theta, z = axes
    ri, ro = d["return_inner_mm"], d["return_outer_mm"]
    tip = d["tip_radius_mm"]
    p = np.deg2rad(d["pole_half_angle_deg"])
    cap, end = d["endcap_start_mm"], d["endcap_stop_mm"]
    span = 0., theta[-1]
    all_air = ((0., outer_mm), span, (0., outer_mm))
    iron = [((tip, ri), (0., p), (0., d["pole_half_length_mm"])),
            ((ri, ro), span, (0., end))]
    if shield:
        iron.append(((tip, ri), span, (cap, end)))
    matrix = _matrix(axes, all_air)
    rhs = _source(axes, d, all_air)
    for region in iron:
        delta = d["relative_permeability"]-1.
        matrix += delta*_matrix(axes, region)
        rhs += delta*_source(axes, d, region)
    # psi=0 between opposite poles, on axis and on the outer box.
    # Pole centre and midplane carry natural homogeneous Neumann conditions.
    shape = tuple(map(len, axes))
    free = np.arange(np.prod(shape)).reshape(shape)[1:-1, :-1, :-1].ravel()
    a = matrix[free][:, free].tocsc()
    a.eliminate_zeros()
    u = np.zeros_like(rhs)
    u[free] = splu(a, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.,
                   options={"SymmetricMode": True}).solve(rhs[free])
    residual = np.linalg.norm(a @ u[free]-rhs[free])/np.linalg.norm(rhs[free])
    if not np.isfinite(residual) or residual > 1.e-8:
        raise ValueError("3-D hexapole FEM solve did not converge")
    return HexField(r, theta, z, u.reshape(shape), float(residual), len(free))


@lru_cache(maxsize=3)
def hex_profile(scale=1., outer_mm=200.):
    """Return local z (mm) and G (T/mm²/A) for By=G*(x²-y²), Bx=2G*x*y.

    The first pole centre is rotated +30 degrees from the FEM meridian.
    No hard-edge taper has been applied to these samples.
    """
    z, g = solve_hex(scale, outer_mm).profile()
    z.setflags(write=False)
    g.setflags(write=False)
    return z, g
