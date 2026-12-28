"""Move the Normal observation plane through the objective's local FEM field.

Offsets are from the original upper specimen surface, positive downstream.
Each observation assumes the specimen has moved, with vacuum before it. No
specimen interaction occurs in this illumination calculation. Every plane
starts at the same archived endpoint, never at the previous scan position.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from pathlib import Path

import numpy as np
from numba import njit
from scipy.constants import c, e, h
from scipy.interpolate import CubicSpline
from scipy.linalg import solve_triangular

from temsim.fem.diffraction import wavelength_nm
from temsim.fem.large_angle_wave import _basis, _polynomial, _powers
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.relay import trial_currents
from temsim.fem.window_study import WindowStudy
from temsim.physics.bore_interpolation import column_samples, inner_coefficients
from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.fem_inner_batch import _plane
from temsim.physics.joint_fem_column import RoundFlux

if __package__:
    from .geometric_wave import _orders, _polar_fit
    from .normal_transport import _spot
    from .normal_wave import sixfold
else:
    from geometric_wave import _orders, _polar_fit
    from normal_transport import _spot
    from normal_wave import sixfold


@dataclass(frozen=True)
class _LocalField:
    z_m: float
    field_sha256: str
    cell_m: float
    spline: CubicSpline
    flux: RoundFlux
    shape: tuple

    def nodes(self, offsets_nm):
        """Match column_inputs at the requested (possibly decreasing) RK nodes."""
        z = self.z_m+np.asarray(offsets_nm)*1.e-9
        # The transverse Taylor projection is linear and independent of z.
        # Apply it ahead of the cubic spline to avoid caching a 4D spline.
        correction = self.flux.apply(z, np.zeros((len(z), *self.shape)))
        return self.spline(z)+inner_coefficients(correction)


def prepare(relay_path):
    """Reconstruct one installed Normal winding state for many local traces."""
    profile = load_profile(default_fem_profile())
    current = trial_currents(profile, load_profile(Path(relay_path)))
    study = WindowStudy(profile, load_bore_table(profile, "column"))
    table = study.compose(study.currents | current)
    z_m = profile["specimen_upper_surface_z_mm"]*1.e-3
    return _local_field(z_m, table)


def _local_field(z_m, table):
    samples = column_samples(table)
    z, r = table["z_m"], table["radii_m"]
    if ("objective_field" in table or not z[0] <= z_m-250.e-9 < z_m+250.e-9 <= z[-1]
            or samples.shape[2] < 12 or not np.allclose(np.diff(r), r[1], rtol=1.e-10, atol=1.e-14)):
        raise ValueError("Require installed cylindrical FEM data across the local scan")
    return _LocalField(z_m, str(table["field_sha"]), float(r[1]),
                       CubicSpline(z, inner_coefficients(samples), axis=0, extrapolate=False),
                       RoundFlux(z, r, samples), samples.shape[1:])


def _inputs(state, rays):
    end = np.asarray(rays["end"], dtype=float)
    energy = np.asarray(rays["energy_eV"], dtype=float)
    if (end.ndim != 2 or end.shape[1] != 4 or not len(end) or energy.shape != (len(end),)
            or not np.isfinite(end).all() or not np.isfinite(energy).all() or np.any(energy <= 0.)
            or np.max(np.sum(end[:, :2]**2, axis=1)) > (1.15*state.cell_m)**2
            or not np.isclose(float(rays["axial_field_T"]), state.nodes([0.])[0, 0, 2],
                              rtol=1.e-13, atol=1.e-14)):
        raise ValueError("Require physical endpoints and the matching original specimen field")
    return end, energy


@njit(cache=True)
def _integrate(end, energy, nodes, cell_m, step_m):
    """Use the beam solver's relativistic magnetic RK4, with either sign of dz."""
    result = np.empty_like(end)
    block = 128
    work = np.empty((6, block))
    for i in range(0, len(end), block):
        n = min(block, len(end)-i)
        for j in range(n):
            for k in range(4):
                work[k, j] = end[i+j, k]
            en = energy[i+j]
            work[4, j] = sqrt(en*(en+2.*REST_EV))
        for t in range(0, len(nodes)-1, 2):
            _plane(work, n, nodes[t], nodes[t+1], nodes[t+2], step_m, cell_m, -c,
                   (1.15*cell_m)**2)
            for j in range(n):
                if work[5, j] != 0.:
                    raise ValueError("Left the near-axis FEM domain")
        for j in range(n):
            for k in range(4):
                result[i+j, k] = work[k, j]
    return result


def _offset(dz_nm):
    dz = float(dz_nm)
    if not abs(dz) <= 250.:
        raise ValueError("Expected a local observation plane within ±250 nm")
    return dz


def _plane_data(state, end, energy, dz):
    nodes = state.nodes([0., dz*.5, dz])
    actual = _integrate(end, energy, nodes, state.cell_m, dz*1.e-9) if dz else end.copy()
    return actual, float(nodes[-1, 0, 2])


def propagate(state, rays, dz_nm):
    """Return a measurement-ready copy sharing immutable launch/weight arrays."""
    end, energy = _inputs(state, rays)
    actual, bz = _plane_data(state, end, energy, _offset(dz_nm))
    return dict(rays, end=actual, axial_field_T=bz)


def audit(state, rays):
    """Step refinement and reversibility checks at both ends of the allowed range."""
    end, energy = _inputs(state, rays)
    ids = np.linspace(0, len(end)-1, min(len(end), 2048), dtype=int)
    end, energy = end[ids], energy[ids]
    rows = []
    for dz in (-250., 250.):
        nodes = state.nodes(np.linspace(0., dz, 5))
        full = _integrate(end, energy, nodes[::2].copy(), state.cell_m, dz*1.e-9)
        half = _integrate(end, energy, nodes, state.cell_m, dz*.5e-9)
        back = _integrate(full, energy, nodes[::-2].copy(), state.cell_m, -dz*1.e-9)
        drift = end[:, :2]+end[:, 2:]*(dz*1.e-9)
        def peak(x):
            return float(np.linalg.norm(x, axis=1).max())
        rows.append(dict(dz_nm=dz, axial_field_T=float(nodes[-1, 0, 2]),
                         refinement_pm=peak((full-half)[:, :2])*1.e12,
                         refinement_slope=peak((full-half)[:, 2:]),
                         roundtrip_pm=peak((back-end)[:, :2])*1.e12,
                         roundtrip_slope=peak((back-end)[:, 2:]),
                         drift_difference_pm=peak(full[:, :2]-drift)*1.e12))
    return dict(field_sha256=state.field_sha256, specimen_z_mm=state.z_m*1.e3,
                checked=len(ids), tests=rows)


class _Projection:
    """Factor the common weighted degree-nine entrance design once per scan.

    A second QR reduces the stacked block triangles. The resulting left
    projector uses 65 doubles per ray at full bandwidth. No z interpolation
    of trajectories, angular maps or aberration coefficients is involved.
    """
    def __init__(self, rays, energy, block=16384):
        w = np.asarray(rays["current_uA"], dtype=float)
        inc = np.asarray(rays["entrance"], dtype=float)[:, 2:]
        n = len(energy)
        if (n < 130 or w.shape != (n,) or inc.shape != (n, 2) or np.any(w <= 0.)
                or not np.isfinite(w).all() or not np.isfinite(inc).all()):
            raise ValueError("Require a finite angular pupil with positive weights")
        self.w = w = w/w.sum()
        uv = inc-w @ inc
        radius = np.linalg.norm(uv, axis=1).max()
        if radius <= 0.:
            raise ValueError("Incoming angles must span a pupil")
        uv /= radius
        mean = float(w @ energy)
        de = energy-mean
        self.factor = -.5e-9*e/h*wavelength_nm(mean)
        self.powers = _powers(9)
        k = len(_powers(3)) if np.ptp(energy) >= 1.e-9 else 0
        m = len(self.powers)+k
        projection = np.empty((n, m))
        boundaries = np.linspace(0, n, max(1, n//block)+1, dtype=int)
        parts = [slice(a, b) for a, b in zip(boundaries, boundaries[1:])]
        triangles = []
        for part in parts:
            basis = _basis(uv[part], self.powers)
            design = np.column_stack((basis, de[part, None]*basis[:, :k]))
            q, r = np.linalg.qr(design*np.sqrt(w[part, None]))
            projection[part] = q
            triangles.append(r)
        q, self.r = np.linalg.qr(np.vstack(triangles))
        condition = np.linalg.cond(self.r)
        if not condition <= 1.e8:
            raise ValueError("Insufficient angular or energy coverage")
        for i, part in enumerate(parts):
            projection[part] = (projection[part] @ q[i*m:(i+1)*m])*np.sqrt(w[part, None])
        self.projection = projection.T
        self.summary = dict(energy_eV=mean, energy_sigma_eV=float(np.sqrt(w @ de**2)),
                            input_slope_radius=float(radius), linear_energy_spatial_order=3 if k else None,
                            map_condition=float(condition))

    def fit(self, end, bz):
        # Recompute canonical angular coordinates and centering at each surface.
        xy = end[:, :2]
        slopes = end[:, 2:]
        target = np.empty_like(end)
        target[:, :2] = slopes/np.sqrt(1.+np.sum(slopes**2, axis=1))[:, None]
        target[:, 0] -= self.factor*bz*xy[:, 1]
        target[:, 1] += self.factor*bz*xy[:, 0]
        target[:, 2:] = (xy-self.w @ xy)*1.e9
        rhs = self.projection @ target
        solution = solve_triangular(self.r, rhs)
        mapping = _polynomial(solution[:len(self.powers)], self.powers)
        norm2 = self.w @ np.sum(target[:, 2:]**2, axis=1)
        residual = sqrt(max(0., norm2-np.sum(rhs[:, 2:]**2)))
        six = sixfold(mapping)
        polar = _polar_fit(mapping)
        for fit in polar["fits"].values():
            for key, term in fit["terms"].items():
                term["radial_at_30_mrad_pm"] = 1000.*term["value_nm"]*.030**int(key[1])
        return dict(self.summary, unexplained_rms_nm=residual, **_orders(mapping),
                    sixth_modes_rms_nm=six, sixfold_rms_nm=float(np.linalg.norm(list(six.values()))),
                    polar=polar)


def scan(state, rays, offsets_nm, *, spots=True):
    """Refit all orders at each requested surface, including local Bz and C10.

    By default add full-bandwidth geometric spot quantiles. Set spots=False
    to skip the current-weighted sorts for a dense aberration-only sweep.
    """
    offsets = [_offset(value) for value in offsets_nm]
    if not offsets:
        raise ValueError("Provide at least one axial offset")
    end, energy = _inputs(state, rays)
    projection = _Projection(rays, energy)
    rows = []
    for dz in offsets:
        actual, bz = _plane_data(state, end, energy, dz)
        row = dict(dz_nm=dz, z_mm=state.z_m*1.e3+dz*1.e-6, axial_field_T=bz,
                   aberrations=projection.fit(actual, bz))
        if spots:
            row["ray"] = _spot(actual, rays["current_uA"], rays["parent_ids"])
        rows.append(row)
    return rows
