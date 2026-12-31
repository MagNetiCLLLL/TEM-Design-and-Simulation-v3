"""Regular near-axis expansion for the cylindrical FEM column export."""

from functools import lru_cache
from math import comb

import numpy as np
from scipy.interpolate import CubicSpline


CYLINDER_STENCIL = "vacuum-centered-radial-fd-v1-direct-outer-ring"
# This verified pre-marker transport archive is shared by Normal and C1 control.
_LEGACY_COLUMN_SHAS = frozenset({
    "7e51df03cbb13e53ba6b4ac06f7543f929056651b8d4b43641aca592720a989f",  # transport
    "de933f0d4ed78bc9e588f675b429a92cd25d68d7e8ee2541d6109c288ed8bfb2",  # native
})


def identify_column(table, verified_sha):
    """Carry provenance through signed winding updates, independently of solution SHA."""
    if "cylinder_stencil" not in table and verified_sha in _LEGACY_COLUMN_SHAS:
        return dict(table, cylinder_stencil=CYLINDER_STENCIL)
    return table


def column_samples(table, samples=None, *, transverse_rings=None):
    """Correct the m=3 potential once, before axial interpolation or flux matching.

    For an axially constant hexapole the centered radial Laplacian continues
    r^3 + h^2*r/8 instead of r^3. B_theta gives the signed complex potential
    without the extra derivative error in Br. Restore the regular r^3*g(r^2)
    profile at fixed wall potential, then differentiate it analytically. Add
    only the change from the old derivative to retain radial edge impulses.
    This leading correction does not eliminate axial discretisation error.
    For a live inner-disk trace, limit only the transverse outputs. The
    complete radial input and every Bz ring remain essential to RoundFlux.

    """
    raw = table["polar_field_T"] if samples is None else samples
    if str(table.get("cylinder_stencil", "")) != CYLINDER_STENCIL:
        return raw
    radii = np.asarray(table["radii_m"], dtype=float)
    z = np.asarray(table["z_m"], dtype=float)
    if (raw.ndim != 4 or raw.shape[:2] != (len(z), len(radii)) or raw.shape[-1] != 3
            or len(radii) < 6 or raw.shape[2] < 10 or radii[0] != 0 or radii[1] <= 0
            or not np.allclose(np.diff(radii), radii[1], rtol=1e-10, atol=1e-14)):
        raise ValueError("Invalid cylindrical vacuum continuation grid")
    # The wider gun continuation overlaps the first 20 mm. It uses a different mesh.
    start = np.searchsorted(z, float(table.get("gun_exit_m", .45)) + .02)
    out = np.array(raw, dtype=float, copy=True)
    r = radii[:-1]  # The outer ring is sampled directly in the gas-side FEM.
    s = r[1:]**2
    bias = r[1]**2/8
    scale = (1 + bias/s[-1])/(s + bias)
    theta = np.arange(raw.shape[2]) * (2*np.pi/raw.shape[2])
    cs, sn = np.cos(theta), np.sin(theta)
    mode = np.exp(3j*theta)
    projection = mode.conj()/len(theta)
    output = slice(1, transverse_rings)
    inner = slice(None, None if transverse_rings is None else transverse_rings-1)
    for j in range(start, len(raw), 512):
        block = out[j:j+512, :-1]
        bt = (np.einsum("zra,a->zr", block[..., 1], cs*projection)
              - np.einsum("zra,a->zr", block[..., 0], sn*projection))
        bz = np.einsum("zra,a->zr", block[:, 1:, :, 2], projection)
        g = bt[:, 1:] * scale / (3j)
        dg = CubicSpline(s, g, axis=1)(s, 1)
        old = np.gradient(bt*r/(3j), r[1], axis=1, edge_order=2)
        delta_r = (3*g + 2*s*dg)*s - old[:, 1:]
        delta_t = 3j*s*g - bt[:, 1:]
        delta_z = bz*(s*scale - 1)
        br = 2*(delta_r[:, inner, None]*mode).real
        bt = 2*(delta_t[:, inner, None]*mode).real
        block[:, output, :, 0] += br*cs - bt*sn
        block[:, output, :, 1] += br*sn + bt*cs
        block[:, 1:, :, 2] += 2*(delta_z[..., None]*mode).real
    return out


@lru_cache(maxsize=8)
def _taylor_weights(na):
    """Map the first four rings to real Cartesian monomials of degree 0..5.

    A regular Cartesian component of angular order m contains powers m,
    m+2, ... . Interpolate just these powers on the nearest independent
    rings. Expand (x+iy)^m (x^2+y^2)^k in coordinates scaled by 2h.
    """
    theta = np.arange(na) * (2*np.pi/na)
    weights = np.zeros((21, 4, na))
    for m in range(6):
        powers = np.arange(m, 6, 2)
        rings = np.arange(len(powers)) + int(m > 0)
        inverse = np.linalg.inv((rings[:, None]/2.)**powers)
        projection = (2 if m else 1) * np.exp(-1j*m*theta)/na
        for k, n in enumerate(powers):
            for a in range(m+1):
                for b in range(k+1):
                    i = n - a - 2*b
                    angular = comb(m, a)*comb(k, b)*(1j**a*projection).real
                    weights[n*(n+1)//2 + i, rings] += inverse[k, :, None]*angular
    weights.setflags(write=False)
    return weights.reshape(21, -1)


def inner_coefficients(fields):
    """Precompute near-axis coefficients once per RK node for a whole bundle."""
    na = fields.shape[2]
    if na < 12:
        return np.empty((0, 21, 3))
    values = fields[:, :4].reshape(len(fields), 4*na, 3)
    return _taylor_weights(na) @ values
