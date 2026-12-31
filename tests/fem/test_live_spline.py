"""Check global axial interpolation and the host-specific fallback."""

import unittest
from unittest.mock import patch

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.physics import live_spline


class LiveSplineTests(unittest.TestCase):
    def test_nonuniform_knots_and_last_knot_keep_the_complete_cubic(self):
        rng = np.random.default_rng(8271)
        z = np.cumsum(rng.lognormal(size=303))
        values = rng.normal(size=(len(z), 41))
        spline = live_spline.LiveSpline(z)
        for end in (None, 76, 52, 302, 303, 1):
            if end is not None:
                values[:end] *= -1.007
            derivatives = spline.slopes(values, end)
            actual = live_spline.coefficients(z, values, derivatives)
            expected = CubicSpline(z, values).c
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    def test_host_rounding_difference_uses_scipy_solver(self):
        z = np.linspace(-1., 1., 19)
        values = np.sin(z[:, None]*np.arange(1, 12))
        spline = live_spline.LiveSpline(z)
        with patch.object(live_spline, "_solve", return_value=np.zeros_like(values)) as wrong:
            for factor in (1., 1.0134):
                field = values*factor
                actual = live_spline.coefficients(z, field, spline.slopes(field))
                expected = CubicSpline(z, field).c
                np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))
            wrong.assert_called_once()
            self.assertFalse(spline.native)
