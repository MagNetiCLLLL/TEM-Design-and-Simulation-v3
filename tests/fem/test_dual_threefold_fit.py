"""Unit tests for the Normal B threefold relay search."""
import unittest

import numpy as np

from tools.nanoprobe_total_field import dual_threefold_fit as fit


class ThreefoldFitTests(unittest.TestCase):
    def test_local_cuts_follow_the_current_centroid(self):
        n = 96
        x = (np.arange(n)-n//2)*fit.core.halo.WIDTH/n
        sigma = .22
        image = np.exp(-.5*((x-.124)**2+(x[:, None]+.092)**2)/sigma**2)
        image /= image.sum()
        ops = fit.core.halo.operators(image, x, half_current=.078313, containment=.40422, half_height=.0259)
        value = fit.observable(ops)(image)
        radii = np.array([.078313, .40422, .5, .75, 1., 1.25, 1.5, 2.])
        self.assertEqual(value.shape, (10,))
        np.testing.assert_allclose(1.+value[:8], np.exp(-.5*(radii/sigma)**2), atol=1.e-11)
        peak = 1./(2*np.pi*sigma**2)
        self.assertAlmostEqual(value[8], peak*(np.exp(-.5*(.0259/sigma)**2)-.5), places=10)
        self.assertGreater(value[9], 0.)

    def test_fine_energy_correction_uses_a_difference_of_slopes(self):
        random = np.random.default_rng(400)
        image = random.normal(size=(3, 3))
        coarse, fine = random.normal(size=(2, 9, 5))
        a, b = random.normal(size=(2, 9, 3, 3))

        def trial(x):
            return image+(coarse @ x).reshape(image.shape)

        def adjoint(x, cost):
            loss, gradient = cost(image+(fine @ x).reshape(image.shape))
            return loss, gradient.ravel() @ fine

        correction = fit.energy_slope(trial, adjoint, np.zeros(5), a, b)
        expected = np.zeros((10, 5))
        for k in (0, 1, 4, 8):
            expected[k] = b[k].ravel() @ fine-a[k].ravel() @ coarse
        np.testing.assert_allclose(correction, expected, atol=1.e-12)

    def test_remap_applies_only_the_missing_angular_slope(self):
        class Pupil:
            @staticmethod
            def model(end, bz, deriv, *, geometric_only):
                return lambda _: end.ravel()

        deriv = np.arange(12*8, dtype=float).reshape(3, 4, 8)
        response = deriv.reshape(12, 8)*fit.core.SCALES[:, None]
        correction = fit.core.angular_slope(
            Pupil(), np.zeros((3, 4)), 0., deriv, lambda image: image, np.zeros(12),
            lambda x: .5*response @ x)
        expected = .5*response
        expected[:, :2] = 0.
        expected[[4, 5, 6, 7, 11]] *= .6
        np.testing.assert_allclose(correction, expected, atol=1.e-12)

    def test_all_branches_require_smaller_widths_and_residuals(self):
        def changes(x):
            result = np.zeros(14)
            result[[0, 1, 4, 8, 11, 12]] = -x[:6]
            return result

        transform = 2.*np.eye(7)
        penalty = .5*np.eye(7)
        angle = np.eye(7)[-1]
        for branch, cfg in fit.SEARCH.items():
            with self.subTest(branch=branch):
                step = fit.propose((changes, transform, penalty, angle), branch)
                x = np.linalg.solve(transform, step)
                upper = np.array([cfg.d50, cfg.d95, cfg.outside, cfg.width, cfg.high_pm, cfg.threefold_pm])
                self.assertTrue(np.all(upper < 0.))
                self.assertTrue(np.all(changes(x)[[0, 1, 4, 8, 11, 12]] <= upper+1.e-6))
                self.assertLessEqual(np.max(abs(penalty @ x)), cfg.cap+1.e-6)
                self.assertLessEqual(cfg.gain_mrad-1.e-6, angle @ x)
                self.assertLessEqual(angle @ x, .29+1.e-6)

    def test_reject_growth_of_d95_even_when_every_other_proxy_improves(self):
        def changes(x):
            result = np.full(14, -10.)
            result[1] = .01
            return result

        model = changes, np.eye(2), np.eye(2), np.array([1., 0.])
        with self.assertRaisesRegex(ValueError, "Infeasible"):
            fit.propose(model, "w7")
