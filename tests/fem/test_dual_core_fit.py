"""Small analytic checks for the measured-pupil Normal search."""
import unittest

import numpy as np

from tools.nanoprobe_total_field import dual_core_fit as fit


class DualCoreFitTests(unittest.TestCase):
    def test_quadratic_mixed_terms_and_scale(self):
        random = np.random.default_rng(450)
        slope = random.normal(size=(3, 6))
        raw = random.normal(size=(3, 6, 6))
        curvature = raw+raw.transpose(0, 2, 1)
        actual = fit.quadratic(lambda x: slope @ x+.5*(x @ curvature @ x), 6)
        np.testing.assert_allclose(actual[0], slope, atol=1.e-14)
        np.testing.assert_allclose(actual[1], curvature, atol=1.e-14)

    def test_centered_disks_and_doublet_overlap(self):
        axis = (np.arange(400)-200)*fit.halo.WIDTH/400
        r2 = (axis-.024)**2+(axis[:, None]+.016)**2

        def image(sigma):
            im = np.exp(-.5*r2/sigma**2)
            return im/im.sum()

        start = image(.05)
        measure = fit.observables(start, axis)
        values = measure(start)
        self.assertEqual(values.shape, (12,))
        np.testing.assert_allclose(values[9:11], 0., atol=1.e-12)
        radii = np.array([.0783, .403, .50, .75, 1., 1.25, 1.5, 2.])
        np.testing.assert_allclose(1.+values[:8], np.exp(-.5*(radii/.05)**2), atol=1.e-10)
        self.assertTrue(np.all(measure(image(.04))[9:11] < 0.))

    def test_infeasible_gain_fails_closed(self):
        model = (lambda x: np.zeros(16), np.eye(2), np.eye(2), np.zeros(2))
        with self.assertRaisesRegex(ValueError, "Infeasible"):
            fit.propose(model, "ca1")
