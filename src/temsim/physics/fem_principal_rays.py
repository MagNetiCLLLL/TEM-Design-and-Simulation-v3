"""Principal rays through a tabulated FEM column field, started at any plane.

Uses the same Lorentz integrator and field tables as the FEM particle
transport (``joint_fem_column``). Rays are nominal: no mechanical stops are
applied, because first-order conjugacy is a property of the fields.
"""
from __future__ import annotations

import numpy as np
from scipy.constants import c
from scipy.interpolate import CubicSpline

from temsim.physics.bore_interpolation import column_samples
from temsim.physics.joint_fem_column import RoundFlux, electric_coefficients, trace_column

_HIGH_TENSION_V = 300000.0


class FEMPrincipalTracer:
    def __init__(self, column_table, electric_table, grid_z_m, kinetic_energy_ev):
        if "polar_field_T" not in column_table:
            raise ValueError("Principal rays require a polar FEM column table")
        self.field_sha256 = str(column_table.get("field_sha", ""))
        self.radii = np.asarray(column_table["radii_m"], float)
        samples = column_samples(column_table)
        self._flux = RoundFlux(column_table["z_m"], self.radii, samples)
        self._field = CubicSpline(np.asarray(column_table["z_m"], float),
                                  np.asarray(samples, float), axis=0)
        r = np.asarray(electric_table["r"], float)
        r = r[: np.searchsorted(r, 0.004) + 2]
        self._r2 = r * r
        self._voltage = np.asarray(electric_table["voltage"], float)[: len(r)] - _HIGH_TENSION_V
        self._ez = np.asarray(electric_table["z"], float)
        self.grid = np.asarray(grid_z_m, float)
        if np.any(np.diff(self.grid) <= 0):
            raise ValueError("The tracking grid must increase strictly")
        self.energy = float(kinetic_energy_ev)
        self._factor = -c  # -2 * c/(2 p_ref) * p_ref, as in the particle transport

    @property
    def specimen_mm(self):
        return float(self.grid[-1] * 1e3)

    def __call__(self, z_start_mm, initial):
        z0 = float(z_start_mm) * 1e-3
        if not self.grid[0] <= z0 < self.grid[-1]:
            raise ValueError(f"Start plane {z_start_mm} mm is outside the tracked column")
        z = np.unique(np.r_[z0, self.grid[self.grid > z0 + 1e-12]])
        nodes = np.empty(2 * len(z) - 1)
        nodes[::2], nodes[1::2] = z, (z[:-1] + z[1:]) / 2
        field = np.ascontiguousarray(self._field(nodes))
        self._flux.apply(nodes, field)
        j = np.searchsorted(self._ez, nodes, side="right") - 1
        dz = self._ez[j + 1] - self._ez[j]
        ep = electric_coefficients(self._voltage, self._r2, j, (nodes - self._ez[j]) / dz, dz)
        initial = np.ascontiguousarray(initial, dtype=float)
        energies = np.full(len(initial), self.energy)
        end, loss, paths = trace_column(initial, energies, z, np.ones(len(z)), np.arange(len(z)),
                                        field, self.radii, np.ascontiguousarray(ep), self._r2,
                                        self._factor, True)
        end = np.where((loss == -1)[:, None], end, np.nan)
        return z * 1e3, paths.astype(float), end
