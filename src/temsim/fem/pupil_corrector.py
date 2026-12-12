"""Independent design study with an ideal energy slit and a C2 phase plate.

The angular impulse is applied at the downstream face of the *physical* C2
foil. The same magnetic and electric integrator runs on both sides. Neither
the transfer function nor the slit has access to a specimen landing.
"""

from __future__ import annotations

import numpy as np
from scipy.constants import c, e, h

from temsim.physics.fei_tip_transport import REST_EV
from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fem_column_geometry import foil_intervals
from temsim.physics.joint_fem_column import _trace_column, column_inputs


def exit_energy_eV(exits):
    u2 = np.sum(exits[:, 3:6] ** 2, axis=1)
    return REST_EV * u2 / (1.0 + np.sqrt(1.0 + u2))


def slit_mask(exits, passband_eV):
    """Absolute kinetic energy at the gun exit. Do not redistribute blocked current."""
    if passband_eV is None:
        return np.ones(len(exits), dtype=bool)
    lo, hi = passband_eV
    if not 0 < lo < hi or not np.isfinite(hi):
        raise ValueError("Invalid energy-slit limits")
    energy = exit_energy_eV(exits)
    return (energy >= lo) & (energy <= hi)


def powers(order):
    if type(order) is not int or not 1 <= order <= 8:
        raise ValueError("Require a polynomial degree between one and eight")
    return [(i, n - i) for n in range(1, order + 1) for i in range(n + 1)]


def response(states, energy, radius_m, order):
    """d(direction cosine)/d(phase coefficient in radians), at fixed kinetic energy."""
    if not np.isfinite(radius_m) or radius_m <= 0 or np.any(energy <= 0):
        raise ValueError("Invalid phase plate radius or kinetic energy")
    x, y = states[:, :2].T / radius_m
    if np.any(x * x + y * y > 1.0 + 1e-9):
        raise ValueError("A ray outside the clear aperture reached the phase plate")
    wave_m = h * c / e / np.sqrt(energy * (energy + 2.0 * REST_EV))
    shape = []
    for i, j in powers(order):
        shape.append(np.column_stack((i * x ** max(0, i - 1) * y**j, j * x**i * y ** max(0, j - 1))))
    return np.stack(shape, axis=2) * (wave_m / (2.0 * np.pi * radius_m))[:, None, None]


def kick(states, impulse):
    """Apply a conservative scalar-phase kick and restore the forward unit direction."""
    result = states.copy()
    slope = states[:, 2:4]
    cosine = slope / np.sqrt(1.0 + np.sum(slope * slope, axis=1, keepdims=True)) + impulse
    longitudinal2 = 1.0 - np.sum(cosine**2, axis=1, keepdims=True)
    if not np.isfinite(longitudinal2).all() or np.any(longitudinal2 <= 0):
        raise ValueError("Non-propagating or invalid phase plate output")
    result[:, 2:4] = cosine / np.sqrt(longitudinal2)
    return result


def potential(states, table, r2):
    s = np.sum(states[:, :2] ** 2, axis=1)
    j = np.searchsorted(r2, s, side="right") - 1
    if np.any((j < 0) | (j >= len(table))):
        raise ValueError("Outside the electric field grid")
    return table[j, 0] + (s - r2[j]) * table[j, 1]


class PlateColumn:
    """Propagate to the plate once. Retain all upstream histories for topology checks."""

    def __init__(self, mesh, table, exits, observations, foil):
        z = mesh["z"]
        self.split = k = int(foil_intervals(z, foil)[-1] + 1)
        self.radius = foil["inner_m"]
        self.stop_m = float(z[k])
        if not len(exits):
            raise ValueError("No gun exits passed the energy slit")
        obs = np.asarray(observations)
        if not (obs[0] == 0 and obs[-1] == len(z) - 1 and np.all(np.diff(obs) > 0) and k in obs):
            raise ValueError("Require sorted observations at the gun exit, plate and specimen")
        self.column = mesh
        initial, energy, field, radii, electric, r2, factor, polar = column_inputs(mesh, table, exits)
        if not polar:
            raise ValueError("Need a polar Hard-Edge FEM field")
        inner = inner_coefficients(field)
        self.bz_T = float(field[-1, 0, 0, 2])
        self._field = field[2 * k :], radii, electric[2 * k :], r2, factor, True, None, inner[2 * k :]
        self._obs = obs[obs >= k] - k
        self._z = z[k:]
        self._stops = mesh["radius"][k:]
        before = obs[obs <= k]
        self.path = np.full((len(initial), len(obs), 2), np.nan, dtype=np.float32)
        self.loss = np.empty(len(initial), dtype=np.int64)
        at = np.empty_like(initial)
        for i in range(0, len(initial), 4096):
            b = slice(i, i + 4096)
            at[b], self.loss[b], self.path[b, : len(before)] = _trace_column(
                initial[b],
                energy[b],
                z[: k + 1],
                mesh["radius"][:k],
                before,
                field[: 2 * k + 1],
                radii,
                electric[: 2 * k + 1],
                r2,
                factor,
                True,
                None,
                inner[: 2 * k + 1],
            )
        if np.any(self.loss < -1):
            raise ValueError("A pre-plate trajectory left the field")
        self.active = live = np.flatnonzero(self.loss == -1)
        if not len(live):
            raise ValueError("No particle reached the plate")
        self.at = at[live]
        self.energy = energy[live] + (
            potential(self.at, electric[2 * k], r2) - potential(initial[live], electric[0], r2)
        )

    def _downstream(self, impulse, *, keep_paths):
        obs = self._obs if keep_paths else np.array([0, len(self._z) - 1])
        incident = kick(self.at, impulse) if impulse is not None else self.at
        end = np.empty_like(incident)
        loss = np.empty(len(end), dtype=np.int64)
        for i in range(0, len(end), 4096):
            b = slice(i, i + 4096)
            end[b], loss[b], history = _trace_column(
                incident[b], self.energy[b], self._z, self._stops, obs, *self._field
            )
            if keep_paths:
                self.path[self.active[b], -len(obs) :] = history
        if np.any(loss < -1):
            raise ValueError("A post-plate trajectory left the field")
        return end, loss

    def calibrate(self, weights, order=6, delta=1e-8):
        """Fit one static phase to training rays via the column's measured 2 x 2 response."""
        if len(self.at) < 4 * len(powers(order)) or not 0 < delta < 1e-4:
            raise ValueError("Insufficient calibration rays or invalid derivative step")

        def xy(impulse):
            end, loss = self._downstream(impulse, keep_paths=False)
            if np.any(loss != -1):
                raise ValueError("Calibration cannot change the downstream transmission")
            return end[:, :2] * 1e9

        base = xy(None)
        jac = np.stack([(xy(v) - xy(-v)) / (2 * delta) for v in delta * np.eye(2)], axis=-1)
        influence = jac @ response(self.at, self.energy, self.radius, order)
        root = np.sqrt(weights[self.active])[:, None]
        design = (influence * root[:, :, None]).reshape(-1, influence.shape[-1])
        coeff, _, rank, singular = np.linalg.lstsq(design, (-base * root).ravel(), rcond=None)
        if rank != influence.shape[-1]:
            raise ValueError("Underconstrained phase calibration")
        return dict(
            order=order,
            phase_rad=coeff.tolist(),
            clear_radius_m=self.radius,
            z_m=self.stop_m,
            derivative_step=delta,
            condition_number=float(singular[0] / singular[-1]),
        )

    def trace(self, plate):
        impulse = None
        if plate:
            if plate["clear_radius_m"] != self.radius or abs(plate["z_m"] - self.stop_m) > 1.0e-12:
                raise ValueError("Phase plate is for a different foil")
            basis = response(self.at, self.energy, self.radius, plate["order"])
            coeff = np.asarray(plate["phase_rad"], dtype=float)
            if coeff.shape != (basis.shape[-1],) or not np.isfinite(coeff).all():
                raise ValueError("Invalid phase plate coefficients")
            impulse = basis @ coeff
        end, loss = self._downstream(impulse, keep_paths=True)
        all_end = np.full((len(self.loss), 4), np.nan)
        all_end[self.active] = end
        all_loss = self.loss.copy()
        all_loss[self.active] = np.where(loss < 0, loss, loss + self.split)
        landed = loss == -1
        _, _, electric, r2, *_ = self._field
        self.sample_energy_eV = self.energy[landed] + (
            potential(end[landed], electric[-1], r2) - potential(self.at[landed], electric[0], r2)
        )
        return all_end, all_loss, self.path
