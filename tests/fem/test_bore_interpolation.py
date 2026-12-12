"""Check the transport correction against independent vacuum solutions."""

import unittest

import numpy as np

from temsim.physics.bore_interpolation import (
    CYLINDER_STENCIL, column_samples, identify_column, inner_coefficients,
)
from temsim.physics.hexapole_stencil import hexapole_stencil
from temsim.physics.joint_fem_column import polar_field


class BoreInterpolationTests(unittest.TestCase):
    def setUp(self):
        self.a = np.arange(32)*2*np.pi/32
        self.r = np.linspace(0., .0028800001, 21)
        self.table = dict(cylinder_stencil=np.array(CYLINDER_STENCIL),
                          z_m=np.array([.45, 1.2]), radii_m=self.r)

    def _vector(self, amplitudes):
        # Include a rotation, an independent dipole and a radial edge term.
        phi = 3*self.a - .62
        br = -amplitudes[:, :1]*np.cos(phi) + .012*np.sin(phi)
        bt = amplitudes[:, 1:]*np.sin(phi)
        bx = br*np.cos(self.a) - bt*np.sin(self.a) + .25
        by = br*np.sin(self.a) + bt*np.cos(self.a)
        return np.stack([bx, by], axis=-1)

    def test_vacuum_correction_is_local_and_preserves_edge_impulses(self):
        for wavelength in (None, 10., 2.):
            case = hexapole_stencil(wavelength_mm=wavelength)
            field = np.zeros((2, 21, 32, 3))
            field[:, 1:-1, :, :2] = self._vector(case["raw"])
            field[:, -1] = 7.
            raw = field.copy()
            corrected = column_samples(self.table, raw)
            np.testing.assert_array_equal(raw, field)
            np.testing.assert_array_equal(corrected[0], field[0])
            np.testing.assert_array_equal(corrected[:, [0, -1]], field[:, [0, -1]])
            np.testing.assert_allclose(corrected[1, 1:-1, :, :2], self._vector(case["regular"]),
                                       rtol=0, atol=3e-14)

    def test_other_orders_and_axial_field(self):
        raw = np.zeros((2, 21, 32, 3))
        raw[..., 2] = 1. + np.cos(3*self.a) + np.sin(2*self.a)
        raw[..., 0] = np.sin(self.a)
        raw[..., 1] = np.cos(self.a)
        corrected = column_samples(self.table, raw)
        np.testing.assert_allclose(corrected[..., :2], raw[..., :2], atol=1e-14)
        scale = (1 + 1/(8*19**2))/(1 + 1/8)
        np.testing.assert_allclose(corrected[1, 1, :, 2],
                                   1. + scale*np.cos(3*self.a) + np.sin(2*self.a), atol=1e-14)

    def test_unknown_provenance_and_linear_superposition(self):
        x, y = np.random.default_rng(70).normal(size=(2, 2, 21, 32, 3))
        untagged = dict(radii_m=self.r, z_m=self.table["z_m"], polar_field_T=x)
        self.assertIs(column_samples(identify_column(untagged, "unrelated")), x)
        self.assertIs(column_samples(dict(untagged, cylinder_stencil="other")), x)
        np.testing.assert_allclose(column_samples(self.table, x-2*y),
                                   column_samples(self.table, x)-2*column_samples(self.table, y),
                                   atol=2e-14)

    def test_regular_polynomials_at_arbitrary_angles(self):
        # Every monomial, including the mixed fifth-degree terms.
        r = self.r/self.r[1]
        x, y = r[:, None]*np.cos(self.a), r[:, None]*np.sin(self.a)
        def basis(u, v):
            return np.stack([u**i*v**(n-i) for n in range(6) for i in range(n+1)])
        field = np.repeat(basis(x, y)[..., None], 3, axis=-1)
        coeff = inner_coefficients(field)
        for radius, angle in ((0., 0.), (.03, 1.25), (.9, -.019), (1., .17), (1.14, 4.98)):
            u, v = radius*np.cos(angle), radius*np.sin(angle)
            values = [polar_field(u, v, radius, j, field, r, None, coeff)[0]
                      for j in range(len(field))]
            np.testing.assert_allclose(values, basis(u, v), rtol=0., atol=2.e-14)

    def test_transition_is_continuous_and_coarse_grid_falls_back(self):
        field = np.random.default_rng(71).normal(size=(1, 21, 32, 3))
        field[:, 0] = field[:, 0, :1]
        self.assertEqual(len(inner_coefficients(field[:, :, :8])), 0)
        coeff = inner_coefficients(field)
        def value(r):
            return np.array(polar_field(r*np.cos(.371), r*np.sin(.371), r,
                                        0, field, self.r/self.r[1], None, coeff))
        for r in (1.15, 1.85):
            eps = 1e-6
            left, mid, right = value(r-eps), value(r), value(r+eps)
            np.testing.assert_allclose(left + right, 2*mid, atol=1e-9, rtol=0.)
