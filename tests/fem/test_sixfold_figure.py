"""Numerical checks for annular sixfold and full-grid outer peak diagnostics."""
import unittest

import numpy as np

from tools.nanoprobe_total_field.sixfold_figure import WIDTH, _annuli, _peak


class SixfoldFigureTests(unittest.TestCase):
    def test_perpendicular_spots_cancel_only_within_the_same_annulus(self):
        x = np.arange(-5, 6)*.020
        mass = np.zeros((len(x), len(x)))
        mass[5, 9] = 3.
        mass[9, 5] = 3.
        mass[7, 5] = 2.
        mass[5, 5] = 1.
        power, sixth = _annuli(x, x, mass, split=1)
        self.assertAlmostEqual(power.sum(), mass.sum())
        self.assertAlmostEqual(sixth[3], 0.)
        self.assertAlmostEqual(sixth[1], -2.)
        self.assertAlmostEqual(sixth[0], 0.)

    def test_split_pixels_match_direct_polar_sum_for_offset_centroid(self):
        x = np.arange(-7, 8)*.008
        dx, dy = x-.0012, x+.0023
        mass = np.random.default_rng(220).random((len(dx), len(dy)))
        power, sixth = _annuli(dx, dy, mass)
        offsets = (np.arange(4)-1.5)*.002
        sx = (dx[:, None]+offsets).ravel()
        sy = (dy[:, None]+offsets).ravel()
        rings = (np.hypot(sx, sy[:, None])/WIDTH).astype(int)
        phase = np.exp(6j*np.arctan2(sy[:, None], sx))
        fine = mass.repeat(4, axis=0).repeat(4, axis=1)/16.
        expected = np.array([(fine*phase)[rings == k].sum() for k in range(len(power))])
        np.testing.assert_allclose(sixth, expected, atol=1.e-12)
        self.assertAlmostEqual(power.sum(), mass.sum())

    def test_peak_excludes_boundary_but_includes_areas_outside_map(self):
        axis = np.arange(-5, 6)*.5
        density = np.zeros((len(axis), len(axis)))
        density[7, 5] = 100.
        density[5, 8] = 2.
        density[5, 0] = 10.
        self.assertEqual(_peak(axis, axis, density), (-2.5, 0., 2.5, 10.))
