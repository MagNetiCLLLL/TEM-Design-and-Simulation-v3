"""Threefold landing error and energy dependence on the incoming round pupil."""
from __future__ import annotations

import numpy as np

from temsim.fem.large_angle_wave import _powers, _basis, _disk


class ThreefoldMerit:
    """Measure the two signed third harmonics of radial + i*tangential error.

    Fit position jointly against incoming direction and energy. The derivative
    describes the sampled full column, including upstream source correlations.
    """
    def __init__(self, entrance, energy_eV, weights, *, threefold_weight=6., energy_weight=5.):
        w = np.asarray(weights, float)
        w = w/w.sum()
        v = entrance[:, 2:] - w @ entrance[:, 2:]
        radius = np.max(np.linalg.norm(v, axis=1))
        drift = (w @ np.sum(entrance[:, :2]*v, axis=1))/(w @ np.sum(v*v, axis=1))
        self.scale = radius, drift
        uv = v/radius
        e = energy_eV - w @ energy_eV
        self.sigma = float(np.sqrt(w @ (e*e)))
        if self.sigma < 1.e-10:
            raise ValueError("Chromatic calibration requires a nonzero energy spread")
        powers = _powers(9)
        n = len(powers)
        k = len(_powers(3))
        basis = _basis(uv, powers)
        x = basis[:, :k]
        design = np.column_stack((basis, e[:, None]*x))
        weighted = design*np.sqrt(w[:, None])
        if np.linalg.cond(weighted) > 1.e8:
            raise ValueError("Inadequate angular and energy sampling for threefold correction")
        fit = np.linalg.pinv(weighted, rcond=1.e-11)*np.sqrt(w)
        # Transform x + iy to the polar basis by exp(-i theta). The terms
        # m=+4 and m=-2 in Cartesian coordinates become m=+3 and m=-3.
        disk, area = _disk()
        theta = np.arctan2(disk[:, 1], disk[:, 0])
        values = _basis(disk, powers)
        modes = []
        for order in (-2, 4):
            angular = values*np.exp(-1j*order*theta[:, None])
            rings = angular.reshape(-1, 64, n).mean(axis=1)
            modes.append(rings*np.sqrt(area.reshape(-1, 64).sum(axis=1)[:, None]))
        self.three = np.vstack(modes) @ fit[:n]
        self.energy = np.linalg.cholesky(x.T @ (x*w[:, None])).T @ fit[n:]
        self.spatial_weight = np.sqrt(threefold_weight)
        self.energy_weight = np.sqrt(energy_weight)*self.sigma

    def measure(self, end):
        xy = end[:, :2]*1.e9
        z = xy[:, 0]+1j*xy[:, 1]
        sensitivity = float(np.linalg.norm(self.energy @ z))
        return dict(threefold_rms_nm=float(np.linalg.norm(self.three @ z)),
                    energy_sigma_eV=self.sigma, effective_sensitivity_nm_per_eV=sensitivity,
                    energy_rms_nm=self.sigma*sensitivity)

    def __call__(self, xy, response):
        z = np.column_stack((xy[:, 0]+1j*xy[:, 1], response[:, 0]+1j*response[:, 1]))
        complex_rows = np.vstack([self.spatial_weight*(self.three @ z),
                                  self.energy_weight*(self.energy @ z)])
        rows = np.vstack([complex_rows.real, complex_rows.imag])
        return rows[:, 0], rows[:, 1:]
