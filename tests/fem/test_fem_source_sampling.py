"""Conservation, support and geometric diagnostics for FEM angular quadrature."""

import unittest

import numpy as np

from temsim.physics.fem_source_sampling import (
    BAND_EDGES, INWARD_PER_NM, angular_quadrature, budget_summary, landing_metrics,
)


class SourceSamplingTests(unittest.TestCase):
    def setUp(self):
        # Choose one ray family with all four bands and one entirely in the tail.
        radius = np.array([3., 40.])
        s = radius/100.
        c = np.sqrt(1.-s*s)
        t = np.array([INWARD_PER_NM*radius[0], .0004])
        first = np.column_stack((radius*1e-9, np.zeros(2), (c-1.)*1e-7,
                                 .001*s-t*c, np.zeros(2), .001*c+t*s))
        self.phase = np.repeat(first, 2, axis=0)
        self.phase[1::2] *= [-1, -1, 1, -1, -1, 1]
        self.weights = np.array([1., 1., 6.5, 6.5])

    def test_current_by_angular_band_and_same_cap_energies(self):
        phase, w, parent, band = angular_quadrature(self.phase, self.weights, 100., 2048, 8)
        self.assertAlmostEqual(w.sum(), 15.)
        # At the inner site b=t, so |residual|=2t sin(|delta|/2).
        expected = 2.*2./np.pi*np.arcsin(np.array(BAND_EDGES)/(2*INWARD_PER_NM*3.))
        np.testing.assert_allclose(np.bincount(band, weights=w), np.diff(np.r_[0., expected, 15.]))
        self.assertTrue(np.any(parent == 1))
        self.assertTrue(np.all(band[parent == 1] == 3))
        np.testing.assert_array_equal(phase[1::2], phase[::2]*[-1, -1, 1, -1, -1, 1])
        np.testing.assert_array_equal(w[::2], w[1::2])
        self.assertEqual(len(np.unique(phase, axis=0)), len(w))
        original = self.phase[2*parent]
        np.testing.assert_allclose(phase[:, 2], original[:, 2])
        np.testing.assert_allclose(np.linalg.norm(phase[:, 3:], axis=1),
                                   np.linalg.norm(original[:, 3:], axis=1))
        normals = phase[:, :3]/1e-7 + [0., 0., 1.]
        np.testing.assert_allclose((phase[:, 3:]*normals).sum(axis=1), .001)
        corrected = phase[:, 3:] - .001*normals
        radial = phase[:, :2]/np.linalg.norm(phase[:, :2], axis=1)[:, None]
        tangent = np.column_stack((radial*normals[:, 2, None], -np.linalg.norm(normals[:, :2], axis=1)))
        corrected += tangent*(INWARD_PER_NM*np.linalg.norm(phase[:, :2]*1e9, axis=1))[:, None]
        np.testing.assert_array_equal(np.searchsorted(BAND_EDGES, np.linalg.norm(corrected, axis=1)), band)

    def test_reproducibility_and_distinct_scrambles(self):
        def draw(seed):
            return angular_quadrature(self.phase, self.weights, 100., 128, seed)[0]

        np.testing.assert_array_equal(draw(3), draw(3))
        self.assertFalse(np.array_equal(draw(3), draw(4)))
        with self.assertRaises(ValueError):
            angular_quadrature(self.phase, self.weights, 100., 127, 7)
        with self.assertRaises(ValueError):
            angular_quadrature(self.phase, self.weights, 80., 128, 7)

    def test_empty_strata_preserve_absolute_current(self):
        _, w, _, bands = angular_quadrature(self.phase[2:], self.weights[2:], 100., 256, 1)
        self.assertAlmostEqual(w.sum(), 13.)
        self.assertTrue(np.all(bands == 3))

    def test_centroid_relative_metrics_and_grouped_effective_counts(self):
        end = np.array([[1e-9, 0., .01, .005], [3e-9, 0., .05, .005]]*2)
        values = landing_metrics(end, np.full(4, .000025), np.array([3, 3, 5, 5]))
        self.assertAlmostEqual(values["sample_pA"], 100.)
        self.assertAlmostEqual(values["rms_radius_nm"], 1.)
        self.assertAlmostEqual(values["d50_nm"], 2.)
        self.assertAlmostEqual(values["d95_nm"], 2.)
        self.assertAlmostEqual(values["alpha95_mrad"], np.arctan(.02)*1000)
        self.assertEqual(values["effective_rays"], 4.)
        self.assertEqual(values["effective_source_pairs"], 2.)
        empty = landing_metrics(np.empty((0, 4)), np.empty(0), np.empty(0, dtype=int))
        self.assertIsNone(empty["d95_nm"])
        self.assertIsNone(empty["d50_nm"])
        self.assertIsNone(empty["linear_focus"])

    def test_d50_and_d95_use_absolute_current_around_the_same_centroid(self):
        end = np.zeros((4, 4))
        end[:, 0] = np.array([-1, 1, -4, 4])*1e-9
        metrics = landing_metrics(end, [42., 42., 8., 8.], [0, 0, 1, 1])
        self.assertAlmostEqual(metrics["d50_nm"], 2.)
        self.assertAlmostEqual(metrics["d95_nm"], 8.)

    def test_linear_focus_separates_rms_and_d95_on_identical_rays(self):
        # 96% comes to a point at +100 nm. A symmetric halo comes to a
        # point at -100 nm with twice the slope and shifts the RMS optimum.
        end = np.array([[1e-9, 0., -.01, 0.], [-1e-9, 0., .01, 0.],
                        [2e-9, 0., .02, 0.], [-2e-9, 0., -.02, 0.]])
        focus = landing_metrics(end, [48., 48., 2., 2.], [0, 0, 1, 1])["linear_focus"]
        self.assertAlmostEqual(focus["d95_offset_nm"], 100.)
        self.assertAlmostEqual(focus["d95_nm"], 0.)
        self.assertAlmostEqual(focus["rms_offset_nm"], 100.*(.96-.16)/(.96+.16))
        self.assertGreater(focus["rms_radius_nm"], 0.)
        end[:, 2:] = [.01, .05]
        self.assertIsNone(landing_metrics(end, np.ones(4), np.arange(4))["linear_focus"])

    def test_exact_95_percent_core_is_not_rounded_into_the_halo(self):
        # A sequential CDF of 1900 equal 1/2000 currents falls short of .95.
        # The core converges at +100 nm and the halo at -100 nm.
        core = np.array([[1e-9, 0., -.01, 0.], [-1e-9, 0., .01, 0.]])
        halo = np.array([[2e-9, 0., .02, 0.], [-2e-9, 0., -.02, 0.]])
        end = np.vstack((np.tile(core, (950, 1)), np.tile(halo, (50, 1))))
        for rays in (end, end[::-1]):
            metrics = landing_metrics(rays, np.ones(2000), np.arange(2000) // 2)
            self.assertAlmostEqual(metrics["d95_nm"], 2.)
            self.assertAlmostEqual(metrics["alpha95_mrad"], np.arctan(.01)*1000)
            focus = metrics["linear_focus"]
            self.assertAlmostEqual(focus["d95_offset_nm"], 100.)
            self.assertAlmostEqual(focus["d95_nm"], 0.)

    def test_slightly_under_95_percent_requires_halo_at_every_plane(self):
        # A fixed epsilon allowance would incorrectly admit the core alone.
        end = np.array([[1e-9, 0., -.01, 0.], [-1e-9, 0., .01, 0.],
                        [2e-9, 0., .02, 0.], [-2e-9, 0., -.02, 0.]])
        core = .95 - 2.e-15
        metrics = landing_metrics(end, [core, core, 1-core, 1-core], [0, 0, 1, 1])
        self.assertAlmostEqual(metrics["d95_nm"], 4.)
        self.assertAlmostEqual(metrics["alpha95_mrad"], np.arctan(.02)*1000)
        focus = metrics["linear_focus"]
        self.assertAlmostEqual(focus["d95_offset_nm"], -100./3.)
        self.assertAlmostEqual(focus["d95_nm"], 8./3.)

    def test_static_and_moving_currents_share_one_coverage_boundary(self):
        # Include very small positive currents, beyond the int64 sweep range.
        end = np.array([[1e-9, 0., -.01, 0.], [-1e-9, 0., .01, 0.],
                        [0., 0., 0., 0.], [0., 0., 0., 0.],
                        [3e-9, 0., 0., 0.], [-3e-9, 0., 0., 0.]])
        metrics = landing_metrics(end, [.4, .4, .15, 1.e-25, .025, .025], np.arange(6))
        self.assertAlmostEqual(metrics["d95_nm"], 2.)
        self.assertAlmostEqual(metrics["linear_focus"]["d95_offset_nm"], 100.)
        self.assertAlmostEqual(metrics["linear_focus"]["d95_nm"], 0.)

    def test_linear_d95_optimum_at_intersection_of_two_ray_families(self):
        end = np.array([[2e-9, 0., .01, 0.], [-2e-9, 0., -.01, 0.],
                        [1e-9, 0., -.01, 0.], [-1e-9, 0., .01, 0.]])
        focus = landing_metrics(end, np.ones(4), np.arange(4))["linear_focus"]
        self.assertAlmostEqual(focus["d95_offset_nm"], -50.)
        self.assertAlmostEqual(focus["d95_nm"], 3.)

    def test_budget_comparison_retains_zero_throughput_scrambles(self):
        def result(n, value):
            return dict(emitted=n, sample_pA=value or 0., rms_radius_nm=value,
                        d95_nm=value, alpha95_mrad=value)

        summaries = budget_summary([result(64, 2.), result(64, 4.), result(32, 1.),
                                    result(32, 3.), result(128, None), result(128, 8.)])
        self.assertEqual(summaries[1]["metrics"]["d95_nm"]["change_from_previous_mean"], 1.)
        self.assertIsNone(summaries[2]["metrics"]["d95_nm"])
        self.assertEqual(summaries[2]["metrics"]["sample_pA"]["mean"], 4.)
