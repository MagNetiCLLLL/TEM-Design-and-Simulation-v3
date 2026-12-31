"""Stationary relativistic Lorentz transport in tabulated FEM bore fields (SI)."""

from math import atan2, cos, pi, sin, sqrt

import numpy as np
from numba import njit, prange
from scipy.interpolate import CubicSpline

from temsim.physics.bore_interpolation import column_samples, inner_coefficients
from temsim.physics.fei_tip_transport import REST_EV


@njit
def polynomial_field(x, y, radius, node, field, scales):
    bx = by = bz = 0.0
    remaining = 1.0
    for layer in range(len(scales)):
        scale = scales[layer]
        mix = 1.0
        if layer + 1 < len(scales):
            t = min(1.0, max(0.0, (scale - radius) / (0.16 * scale)))
            mix = t * t * (3.0 - 2.0 * t)
        weight = remaining * mix
        remaining *= 1.0 - mix
        if weight > 0.0:
            u, v = x / scale, y / scale
            term = 0
            for degree in range(6):
                for i in range(degree + 1):
                    basis = weight * u**i * v ** (degree - i)
                    bx += basis * field[node, layer, term, 0]
                    by += basis * field[node, layer, term, 1]
                    bz += basis * field[node, layer, term, 2]
                    term += 1
        if remaining == 0.0:
            break
    return bx, by, bz


@njit(inline="always")
def four_weights(t):
    """Lagrange weights at t on nodes -1, 0, 1 and 2."""
    return (
        -t * (t - 1) * (t - 2) / 6,
        (t + 1) * (t - 1) * (t - 2) / 2,
        -(t + 1) * t * (t - 2) / 2,
        (t + 1) * t * (t - 1) / 6,
    )


POLAR_INTERPOLATION = "cartesian-taylor5-hexapole-round-flux-v3"


class RoundFlux:
    """Enforce the round-field flux relation at the actual RK evaluation nodes.

    A central difference on the FEM export grid and the derivative of the
    interpolated Bz disagree in short objective fringes. Interpolating Br
    independently then gives even a meridional ray a spurious angular impulse.
    In a regular, axisymmetric field, Br = -d(A_theta)/dz where
    A_theta = integral_0^(r²) Bz(s,z) ds / (2r). Integrate the radial spline
    in s=r², which is smooth at the axis. Only the azimuthal mean of Br
    is replaced. The full non-axisymmetric response remains in the table.
    """
    def __init__(self, z_m, radii_m, samples, *, output_rings=None):
        r = np.asarray(radii_m, dtype=float)
        if (r.ndim != 1 or len(r) < 4 or r[0] != 0 or np.any(np.diff(r) <= 0)
                or samples.ndim != 4 or samples.shape[:2] != (len(z_m), len(r))
                or samples.shape[2] < 4 or samples.shape[3] != 3):
            raise ValueError("Expected a polar bore table with increasing radii from zero")
        azimuth = np.arange(samples.shape[2]) * (2*np.pi / samples.shape[2])
        self.direction = np.column_stack((np.cos(azimuth), np.sin(azimuth)))
        # Keep the complete contiguous radial layout for the einsum reduction.
        # Slicing its input would change NumPy summation order.
        br = np.einsum("zrac,ac->zr", samples[..., :2], self.direction) / len(azimuth)
        bz = np.mean(samples[..., 2], axis=2)
        integral = CubicSpline(r*r, np.eye(len(r))).antiderivative()
        weights = integral(r*r) - integral(0.)
        weights[1:] /= 2*r[1:, None]
        # Every output radius still integrates Bz over the complete radial stencil.
        self._potential = CubicSpline(z_m, (bz @ weights.T)[:, :output_rings], axis=0, extrapolate=False)
        self._radial = CubicSpline(z_m, br[:, :output_rings], axis=0, extrapolate=False)

    def apply(self, nodes, field):
        """Correct a fresh axial spline evaluation in place, including block traces."""
        delta = -self._potential(nodes, 1) - self._radial(nodes)
        if not np.isfinite(delta).all():
            raise ValueError("Radial flux evaluation left the tabulated field")
        # Avoid materialising a full second transport table.
        for start in range(0, len(nodes), 512):
            block = slice(start, start + 512)
            for k in range(2):
                field[block, :, :, k] += delta[block, :, None] * self.direction[:, k]
        return field


@njit
def axis_slopes(field):
    """Cartesian first derivatives in units of one radial cell.

    Only the first angular harmonic of a smooth Cartesian component can
    contribute to its linear term. Project the first two rings onto that
    harmonic and eliminate the cubic term by Richardson extrapolation.
    """
    na = field.shape[2]
    result = np.zeros((len(field), 2, 3))
    for j in range(na):
        a = j * (2 * pi / na)
        cx, cy = cos(a) / (3 * na), sin(a) / (3 * na)
        for i in range(len(field)):
            for k in range(3):
                f0 = field[i, 0, 0, k]
                value = 8 * (field[i, 1, j, k] - f0) - (field[i, 2, j, k] - f0)
                result[i, 0, k] += cx * value
                result[i, 1, k] += cy * value
    return result


@njit
def _inner_value(x, y, coeff):
    result = 0.
    for j in range(5, -1, -1):
        row = 0.
        for i in range(5-j, -1, -1):
            n = i+j
            row = row*x + coeff[n*(n+1)//2+i]
        result = result*y + row
    return result


@njit
def polar_field(x, y, radius, node, field, radii, slopes=None, inner=None):
    """Use a regular Taylor field near the axis and a periodic cubic farther out."""
    nr, na = len(radii), field.shape[2]
    # A population trial can materialize only the central RK tables on
    # its first pass. Never clamp the physical radius to the shorter table.
    # An unavailable four-point stencil at *any* stage invalidates this
    # trajectory, including steps which would end in an aperture stop.
    if field.shape[1] < nr and (not np.isfinite(radius) or radius/radii[1] >= field.shape[1]-2):
        return np.nan, np.nan, np.nan
    r = min(nr - 1.0, radius / radii[1])
    blend = 0.
    ix = iy = iz = 0.
    if inner is not None and len(inner) and r < 1.85:
        u, v = x/(2*radii[1]), y/(2*radii[1])
        ix = _inner_value(u, v, inner[node, :, 0])
        iy = _inner_value(u, v, inner[node, :, 1])
        iz = _inner_value(u, v, inner[node, :, 2])
        if r <= 1.15:
            return ix, iy, iz
        t = (1.85-r)/.70
        blend = t*t*(3.-2.*t)
    i = min(nr - 3, max(1, int(r)))
    a = (atan2(y, x) % (2 * pi)) * na / (2 * pi)
    j = int(a)
    wr, wa = four_weights(r - i), four_weights(a - j)
    bx = by = bz = 0.0
    if r < 1.0:
        if slopes is None:
            slopes = axis_slopes(field)
        # Remove the radial cubic's one-sided derivative (which can give
        # a hexapole an unphysical linear term). The Hermite correction
        # vanishes with its first derivative on the first measured ring.
        h = (1 - r) ** 2
        s = r * h / 6
        wr = (wr[0] + 11*s, wr[1] - 18*s, wr[2] + 9*s, wr[3] - 2*s)
        dx, dy = x * h / radii[1], y * h / radii[1]
        bx = dx * slopes[node, 0, 0] + dy * slopes[node, 1, 0]
        by = dx * slopes[node, 0, 1] + dy * slopes[node, 1, 1]
        bz = dx * slopes[node, 0, 2] + dy * slopes[node, 1, 2]
    for k in range(4):
        for l in range(4):
            w = wr[k] * wa[l]
            v = field[node, i + k - 1, (j + l - 1) % na]
            bx += w * v[0]
            by += w * v[1]
            bz += w * v[2]
    return (bx + blend*(ix-bx), by + blend*(iy-by), bz + blend*(iz-bz))


@njit
def derivative(p, node, energy, phi0, field, scales, electric, r2, factor, polar=False, slopes=None, inner=None):
    x, y, tx, ty = p
    s = x * x + y * y
    radius = sqrt(s)
    if polar:
        bx, by, bz = polar_field(x, y, radius, node, field, scales, slopes, inner)
    else:
        bx, by, bz = polynomial_field(x, y, radius, node, field, scales)
    j = min(len(r2) - 2, max(0, np.searchsorted(r2, s, side="right") - 1))
    v0, dv, ez0, dez = electric[node, j]
    ds = s - r2[j]
    kin = energy + (v0 + ds * dv - phi0)
    pc = sqrt(kin * (kin + 2.0 * REST_EV))
    norm2 = 1.0 + tx * tx + ty * ty
    magnetic = factor * sqrt(norm2) / pc
    electrostatic = -(kin + REST_EV) * norm2 / (pc * pc)
    ez = ez0 + ds * dez
    return (
        tx,
        ty,
        magnetic * (ty * bz - (1.0 + tx * tx) * by + tx * ty * bx)
        + electrostatic * (-2.0 * x * dv - tx * ez),
        magnetic * ((1.0 + ty * ty) * bx - tx * bz - tx * ty * by)
        + electrostatic * (-2.0 * y * dv - ty * ez),
    )


@njit(inline="always")
def advance(p, k, h):
    return (p[0] + h * k[0], p[1] + h * k[1], p[2] + h * k[2], p[3] + h * k[3])


def trace_column(
    initial, energies, z, aperture, observations, fields, scales, ep, r2, factor, polar=False,
    contacts=None, *, precise_paths=False,
):
    """Keep the compact population history or retain double precision for single rays."""
    inner = inner_coefficients(fields) if polar else np.empty((0, 21, 3))
    return _trace_column(initial, energies, z, aperture, observations, fields, scales, ep, r2,
                         factor, polar, contacts, inner, np.float64 if precise_paths else np.float32)


@njit(parallel=True, nogil=True, cache=True)
def _trace_column(
    initial, energies, z, aperture, observations, fields, scales, ep, r2, factor, polar,
    contacts, inner, path_dtype=np.float32,
):
    paths = np.full((len(initial), len(observations), 2), np.nan, path_dtype)
    endpoint = initial.copy()
    loss = np.full(len(initial), -1)
    slopes = axis_slopes(fields) if polar and not len(inner) else np.empty((0, 2, 3))
    for ray in prange(len(initial)):
        x, y, tx, ty = initial[ray]
        p = (x, y, tx, ty)
        s = x * x + y * y
        j = np.searchsorted(r2, s, side="right") - 1
        if j < 0 or j >= len(r2) - 1:
            loss[ray] = -2
            continue
        phi0 = ep[0, j, 0] + (s - r2[j]) * ep[0, j, 1]
        energy = energies[ray]
        obs = 0
        for i in range(len(z) - 1):
            if i == observations[obs]:
                paths[ray, obs, 0], paths[ray, obs, 1] = p[0], p[1]
                obs += 1
            h = z[i + 1] - z[i]
            a = derivative(p, 2 * i, energy, phi0, fields, scales, ep, r2, factor, polar, slopes, inner)
            p2 = advance(p, a, h / 2.0)
            b = derivative(p2, 2 * i + 1, energy, phi0, fields, scales, ep, r2, factor, polar, slopes, inner)
            p3 = advance(p, b, h / 2.0)
            c = derivative(p3, 2 * i + 1, energy, phi0, fields, scales, ep, r2, factor, polar, slopes, inner)
            p4 = advance(p, c, h)
            d = derivative(p4, 2 * i + 2, energy, phi0, fields, scales, ep, r2, factor, polar, slopes, inner)
            nxt = advance(
                advance(advance(advance(p, a, h / 6.0), b, h / 3.0), c, h / 3.0),
                d,
                h / 6.0,
            )
            ends = max(p[0] ** 2 + p[1] ** 2, nxt[0] ** 2 + nxt[1] ** 2)
            swept = max(
                ends,
                p2[0] ** 2 + p2[1] ** 2,
                p3[0] ** 2 + p3[1] ** 2,
                p4[0] ** 2 + p4[1] ** 2,
            )
            if not np.isfinite(sum(nxt)):
                loss[ray] = -2
                if contacts is not None:
                    contacts[ray] = (p[0], p[1], z[i])
                break
            if ends > aperture[i] ** 2 and aperture[i] <= scales[-1] and aperture[i] ** 2 < r2[-1]:
                loss[ray] = i
                if contacts is not None:
                    # Terminate at the entry face if already outside its bore, otherwise
                    # at the first cylinder crossing along this accepted RK step's chord.
                    px, py = p[:2]
                    dx, dy = nxt[0] - px, nxt[1] - py
                    fraction = 0.
                    c0 = px*px + py*py - aperture[i]**2
                    if c0 < 0.:
                        dot = px*dx + py*dy
                        norm2 = dx*dx + dy*dy
                        root = sqrt(dot*dot - norm2*c0)
                        fraction = -c0/(dot+root) if dot >= 0. else (root-dot)/norm2
                    contacts[ray, 0] = px + fraction*dx
                    contacts[ray, 1] = py + fraction*dy
                    contacts[ray, 2] = z[i] + fraction*h
                break
            if swept > scales[-1] ** 2 or swept >= r2[-1]:
                loss[ray] = -2
                if contacts is not None:
                    contacts[ray] = (p[0], p[1], z[i])
                break
            if ends > aperture[i] ** 2:
                loss[ray] = i
                break
            p = nxt
        if loss[ray] == -1:
            endpoint[ray] = p
            paths[ray, -1, 0], paths[ray, -1, 1] = p[0], p[1]
    return endpoint, loss, paths


def electric_coefficients(voltage, r2, j, fraction, dz):
    """Potential and SI field coefficients at each whole and half RK step."""
    bottom = voltage[:, j].T
    delta = voltage[:, j + 1].T - bottom
    phi = bottom + delta * fraction[:, None]
    ez = -delta / dz[:, None]
    return np.stack(
        (
            phi[:, :-1],
            np.diff(phi) / np.diff(r2),
            ez[:, :-1],
            np.diff(ez) / np.diff(r2),
        ),
        axis=-1,
    )


def polar_samples(table, nodes, *, transverse_rings=None):
    """Validate the cylindrical export and continue its full radial stencil."""
    samples = table["polar_field_T"]
    scales = table["radii_m"]
    if (
        samples.ndim != 4
        or scales.ndim != 1
        or samples.shape[:2] != (len(table["z_m"]), len(scales))
        or samples.shape[-1] != 3
        or min(samples.shape[1:3]) < 4
        or scales[0] != 0
        or scales[1] <= 0
        or not np.allclose(np.diff(scales), scales[1], atol=1e-14, rtol=1e-10)
        or not np.allclose(samples[:, 0], samples[:, 0, :1], rtol=1e-12, atol=1e-15)
        or nodes[0] < table["z_m"][0]
        or nodes[-1] > table["z_m"][-1]
    ):
        raise ValueError("Invalid periodic polar magnetic field table")
    # For inverse objective designs the combined native grid is for
    # display. Interpolate just the FEM part and evaluate the harmonic
    # addition at every actual RK node, including half steps.
    if "objective_field" in table:
        samples = table["winding_only_T"]
    # Live inner-disk transport needs only four transverse rings. The
    # axial field and radial derivative still use the complete stencil.
    samples = column_samples(table, samples, transverse_rings=transverse_rings)
    return samples, scales


def column_launch(mesh, gun_exit):
    """Prepare the electric force, kinetic energies and directions at the gun exit."""
    r = mesh["electric_r"]
    r = r[: np.searchsorted(r, 0.004) + 2]
    r2 = r * r
    voltage = mesh["electric_v"][: len(r)] - 300000.0
    j = mesh["electric_index"]
    ep = electric_coefficients(voltage, r2, j, mesh["electric_fraction"], mesh["electric_dz"])
    u = gun_exit[:, 3:6]
    u2 = (u * u).sum(axis=1)
    energy = REST_EV * u2 / (np.sqrt(1.0 + u2) + 1.0)
    initial = np.column_stack((gun_exit[:, :2], u[:, :2] / u[:, 2, None]))
    factor = (
        -2.0
        * float(mesh["reference_factor"])
        * np.sqrt(300000.0 * (300000.0 + 2.0 * REST_EV))
    )
    return initial, energy, np.ascontiguousarray(ep), r2, factor


def column_inputs(mesh, table, gun_exit, *, output_rings=None):
    """Prepare the common Lorentz data. A restricted trial must replay any domain loss."""
    z = mesh["z"]
    nodes = np.empty(2 * len(z) - 1)
    nodes[::2], nodes[1::2] = z, (z[:-1] + z[1:]) / 2
    polar = "polar_field_T" in table
    if polar:
        samples, scales = polar_samples(table, nodes)
    else:
        if int(table["degree"]) != 5 or table["layers"].shape[2:] != (21, 3):
            raise ValueError("Unsupported magnetic field interpolation order")
        scales = table["scales"]
        samples = table["layers"].swapaxes(0, 1)
    if not polar or "objective_field" in table:
        output_rings = None
    if output_rings is not None and output_rings < 4:
        raise ValueError("The Taylor and cubic stencils need at least four rings")
    # The ring outputs are independent along Z. The flux correction still
    # uses every native radial sample and the original reduction order.
    field = CubicSpline(table["z_m"], samples[:, :output_rings], axis=0)(nodes)
    if polar:
        RoundFlux(table["z_m"], scales, samples, output_rings=output_rings).apply(nodes, field)
        if "objective_field" in table:
            from temsim.fem.objective_field import add_at_nodes
            add_at_nodes(table, nodes, field)
    initial, energy, ep, r2, factor = column_launch(mesh, gun_exit)
    return initial, energy, field, scales, ep, r2, factor, polar


def propagate(mesh, table, gun_exit):
    z = mesh["z"]
    initial, energy, field, scales, ep, r2, factor, polar = column_inputs(mesh, table, gun_exit)
    obs = np.unique(np.r_[0, mesh["observations"], len(z) - 1])
    contacts = np.full((len(initial), 3), np.nan)
    endpoint, loss, paths = trace_column(
        initial,
        energy,
        z,
        mesh["radius"],
        obs,
        field,
        scales,
        ep,
        r2,
        factor,
        polar, contacts,
    )
    if np.any(loss < -1):
        failed = np.flatnonzero(loss < -1)
        first = failed[0]
        x, y, zz = contacts[first] * 1000
        raise ValueError(f"{len(failed)} rays left the validated field volume before a physical "
                         f"intercept. First ray {first} last valid step: z={zz:.6g} mm, "
                         f"r={np.hypot(x, y):.6g} mm")
    return endpoint, loss, paths, z[obs]
