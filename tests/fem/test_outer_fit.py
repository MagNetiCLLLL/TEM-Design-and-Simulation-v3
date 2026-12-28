"""Check the physical meaning and differential of the high-order steering terms."""
import unittest

import numpy as np

from tools.nanoprobe_total_field.outer_fit import projection
from tools.nanoprobe_total_field.geometric_wave import _polar_fit
from tools.nanoprobe_total_field.flux_wave import _image_cost
from tools.nanoprobe_total_field.extend_reference import _cohort, _waists


class OuterFitTests(unittest.TestCase):
    def test_original_current_and_parentage_recovered_from_joint_quadrature(self):
        rows = [dict(emitted=n) for n in (4, 2, 1, 1)]
        original = np.array([.08, .13, .22, .57, .42, .58, 1., 1.])
        pooled = original*np.array([.5]*4+[.25]*2+[.125]*2)
        entering = np.array([1, 2, 4, 5, 6, 7])
        parents = np.arange(8) % 3
        rays = np.arange(6)[:, None], entering, pooled, parents
        first = _cohort(rays, rows[:-1], 0)
        fourth = _cohort(rays, rows[-1:], 7)
        np.testing.assert_array_equal(first[2], original[:7]*np.array([4/7]*4+[2/7]*2+[1/7]))
        np.testing.assert_array_equal(first[3], parents[:7])
        np.testing.assert_array_equal(fourth[1], [0])
        np.testing.assert_array_equal(fourth[2], [1.])
        np.testing.assert_array_equal(fourth[3], parents[7:])

    def test_independent_waists_must_be_inside_their_respective_regions(self):
        interval = dict(status="PASS", waist_z_mm=list(range(1, 6)), bounds_mm=[0., 6.], expected_count=5)
        report = dict(large_angle_crossovers=dict(status="PASS", intervals=dict(test=interval)))
        self.assertEqual(_waists(report), [1, 2, 3, 4, 5])
        interval["waist_z_mm"][-1] = 6.
        with self.assertRaises(ValueError):
            _waists(report)

    def test_angle_and_landing_variations_match_the_independent_polar_fit(self):
        # A noncircular pupil with a nonzero vector residual exercises both
        # the change of coordinates and the residual term of the derivative.
        m = np.zeros((10, 10, 4, 2))
        m[1, 0, 0] = [.035, .0004]
        m[0, 1, 1] = [.033, -.0006]
        m[0, 2, 0] = [.001, .0001]
        m[1, 1, 1] = [.003, -.0003]
        m[8, 0, 2] = [.034, .0024]
        m[0, 8, 3] = [.014, .004]
        m[5, 4, 2] = [-.067, .004]
        m[1, 8, 3] = [.022, -.006]
        m[0, 0, 0] = [.0013, -.0008]
        result, idx = projection(m[:, :, :2], m[:, :, 2:])
        rows = [idx[8, 3], idx[8, 3]+1, idx[9, 0]]

        def evaluate(step):
            terms = _polar_fit(m[..., 0]+step*m[..., 1])["fits"]["9"]["terms"]
            return np.array([terms["C83"]["cosine_at_35_mrad_pm"], terms["C83"]["sine_at_35_mrad_pm"],
                             terms["C90"]["radial_at_35_mrad_pm"]])/1.e3

        np.testing.assert_allclose(result[rows, 0], evaluate(0.), rtol=1.e-8, atol=1.e-10)
        h = 1.e-4
        central = (evaluate(h)-evaluate(-h))/(2*h)
        np.testing.assert_allclose(result[rows, 1], central, rtol=1.e-5, atol=1.e-8)

    def test_remote_integral_responds_without_a_change_in_peak_or_total_power(self):
        axis = np.arange(-160, 160)*.01
        sample = np.zeros((len(axis),)*2)
        sample[160, [160, 245, 272, 285]] = [.85, .05, .08, .02]
        cost = _image_cost(axis, [0.]*10+[2.])
        direction = np.zeros_like(sample)
        direction[160, [245, 285]] = [-1., 1.]
        initial, gradient = cost(sample)
        changed, _ = cost(sample+.001*direction)
        self.assertGreater(changed, initial)
        self.assertAlmostEqual((gradient*direction).sum(), (changed-initial)/.001, places=8)
        self.assertAlmostEqual(sample.max(), (sample+.001*direction).max())
