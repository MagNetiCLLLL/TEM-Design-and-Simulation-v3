"""Boundary merit and drive derivatives for Large Angle."""
import unittest

import numpy as np

from temsim.fem.large_angle_wave import _jacobian, _polynomial, _powers
from tools.nanoprobe_total_field.outer_boundary import edge_rows


class OuterBoundaryTests(unittest.TestCase):
    def test_translation_rotation_and_uniform_scale(self):
        q = np.zeros((10, 10, 2, 23))
        q[1, 0, 0, 0] = q[0, 1, 1, 0] = .035
        q[..., 1] = q[..., 0]
        q[0, 0, :, 2] = (.01, -.02)
        q[1, 0, 1, 3] = .035
        q[0, 1, 0, 3] = -.035
        rows = edge_rows(q, 1.8)
        self.assertEqual(rows.shape, (256, 23))
        np.testing.assert_allclose(rows[:, 0], np.sqrt(1.8/256.))
        np.testing.assert_allclose(rows[:, 1], -.5*rows[:, 0], atol=1.e-14)
        np.testing.assert_allclose(rows[:, 2:], 0., atol=1.e-14)
        np.testing.assert_allclose(edge_rows(q, 0.), 0.)
        np.testing.assert_allclose(edge_rows(q/.00197, 1.8), rows, atol=1.e-14)

    def test_all_drive_derivatives_of_distorted_pupil_with_fixed_normalization(self):
        powers = _powers(9)
        rng = np.random.default_rng(5641)
        q = _polynomial(rng.normal(scale=.00015, size=(len(powers), 2, 23)), powers)
        q[1, 0, :, 0] = (.033, -.009)
        q[0, 1, :, 0] = (.011, .034)
        q[2, 0, 0, 0] = .003
        q[0, 2, 0, 0] = -.003
        q[1, 1, 1, 0] = -.006
        weight = 1.25
        rows = edge_rows(q, weight)
        theta = np.linspace(0., 2*np.pi, len(rows), endpoint=False)
        points = np.column_stack((np.cos(theta), np.sin(theta)))
        tangent = np.column_stack((-np.sin(theta), np.cos(theta)))

        def proxy(mapping):
            j = _jacobian(mapping, points)
            return np.linalg.norm(j @ tangent[..., None], axis=(1, 2))/np.linalg.det(j)

        base = proxy(q[..., 0])
        scale = np.sqrt(weight/base.sum())
        np.testing.assert_allclose(rows[:, 0], scale*np.sqrt(base))
        step = 1.e-5
        for k in range(1, q.shape[-1]):
            plus = proxy(q[..., 0]+step*q[..., k])
            minus = proxy(q[..., 0]-step*q[..., k])
            finite = scale*(np.sqrt(plus)-np.sqrt(minus))/(2.*step)
            np.testing.assert_allclose(rows[:, k], finite, rtol=1.e-6, atol=2.e-11)

    def test_invalid_pupil_and_weight(self):
        q = np.zeros((10, 10, 2, 2))
        q[1, 0, 0, 0] = .035
        with self.assertRaises(ValueError):
            edge_rows(q, 1.)
        q[0, 1, 1, 0] = -.035
        with self.assertRaises(ValueError):
            edge_rows(q, 1.)
        q[0, 1, 1, 0] = .035
        with self.assertRaises(ValueError):
            edge_rows(q, -1.)
        q[0, 0, 0, 1] = np.nan
        with self.assertRaises(ValueError):
            edge_rows(q, 1.)
