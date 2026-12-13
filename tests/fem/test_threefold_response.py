"""Algebraic checks for the diagnostics, independent of optical verification."""
import sys
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np


class ThreefoldTests(unittest.TestCase):
    def test_signed_modes_and_origin(self):
        scripts = Path(__file__).resolve().parents[2] / 'tools' / 'nanoprobe_total_field'
        with patch.object(sys, 'path', [str(scripts), *sys.path]):
            from threefold_response import components

        phi = (np.arange(8) + .25) * np.pi / 8
        radii = np.arange(1., 11.)[:, None] / 10
        a = (2 - 1j)*radii**2
        b = (-3 + 4j)*radii**4
        z = 15 + 19j + a*np.exp(-2j*phi) + b*np.exp(4j*phi)
        z = (z[..., None] + np.array([5j, -5j])).ravel()
        xy = np.column_stack((z.real, z.imag)) * 1.e-12
        _, mid, modes = components(xy, phi)
        np.testing.assert_allclose(mid.mean(), 0., atol=1.e-12)
        np.testing.assert_allclose(modes, np.vstack((a.T, b.T)), atol=1.e-12)
        _, _, reversed_modes = components(xy.reshape(-1, 2, 2)[:, ::-1].reshape(-1, 2), phi)
        np.testing.assert_allclose(modes, reversed_modes, atol=1.e-12)

    def test_blocked_field_coefficients(self):
        from temsim.physics.joint_fem_column import electric_coefficients
        r2 = np.array([0., 1., 4., 9.])
        voltage = r2[:, None] + np.arange(8.)[None, :]**2
        index = np.arange(4103) % 7
        dz = np.linspace(.02, .12, len(index))
        frac = np.linspace(0., 1., len(index))
        actual = electric_coefficients(voltage, r2, index, frac, dz)
        lo = voltage[:, index].T
        delta = voltage[:, index+1].T - lo
        phi = lo + delta*frac[:, None]
        ez = -delta / dz[:, None]
        expected = np.stack((phi[:, :-1], np.diff(phi)/np.diff(r2),
                             ez[:, :-1], np.diff(ez)/np.diff(r2)), axis=-1)
        np.testing.assert_array_equal(actual, expected)

    def test_ten_percent_boundary(self):
        scripts = Path(__file__).resolve().parents[2] / 'tools' / 'nanoprobe_total_field'
        with patch.object(sys, 'path', [str(scripts), *sys.path]):
            from paired_convergence import d95_change
        self.assertFalse(d95_change(.15, .135)['converged'])
        self.assertTrue(d95_change(.15, .13501)['converged'])
        self.assertTrue(d95_change(.15, .151)['converged'])
