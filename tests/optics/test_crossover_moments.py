"""Identical crossover decisions with rolling support and one cache per population."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim.optics import relative_crossovers as rc


class CrossoverMomentTests(unittest.TestCase):
    def setUp(self):
        self.z = np.arange(9.)
        # Distinct transverse minima. At the radial minimum (z=4), the
        # closest planes wider in both directions are z=1 and z=7.
        x = np.array([6, 4, 2, 1, 2, 3, 4, 5, 6], np.float32)
        axes = np.column_stack((x, x[::-1]))
        offsets = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], np.float32)
        self.xy = (axes[:, None]*offsets).swapaxes(0, 1)
        self.weights = np.ones(4)
        self.survey = dict(all=dict(bounds_mm=[0., 8.], expected_count=1))

    def compare(self, xy, weights, *surveys):
        cache = rc.CrossoverMoments(xy, weights)
        results = []
        for regions in surveys:
            original = rc.sampled_relative_crossover_report(self.z, xy, weights, regions=regions)
            cached = rc.sampled_relative_crossover_report(self.z, xy, weights, regions=regions, cache=cache)
            self.assertEqual(original, cached)
            results.append(cached)
        return results

    def test_directional_search_and_barriers_keep_the_same_brackets(self):
        split = dict(left=dict(bounds_mm=[0., 4.], expected_count=0),
                     right=dict(bounds_mm=[4., 8.], expected_count=1))
        partial, full = self.compare(self.xy, self.weights, split, self.survey)
        self.assertEqual(partial["intervals"]["left"]["boundary_or_directional_candidates_mm"], [4.])
        self.assertEqual(full["intervals"]["all"]["waist_brackets_mm"], [[1., 7.]])
        self.xy[0, 6:] = np.nan
        blocked, = self.compare(self.xy, self.weights, self.survey)
        self.assertIn(4., blocked["intervals"]["all"]["boundary_or_directional_candidates_mm"])

    def test_changed_support_zero_weight_and_reappearance_are_local_to_each_region(self):
        rng = np.random.default_rng(315)
        xy = rng.normal(size=(9, 60, 2)).astype(np.float32).swapaxes(0, 1)
        w = rng.random(60)
        w[-1] = 0.
        xy[-1, 1:3] = np.nan
        xy[20:59, 3:] = np.nan
        xy[2:20, 7:] = np.nan
        report, = self.compare(xy, w, self.survey)
        self.assertGreater(report["intervals"]["all"]["support_gaps"], 0)
        xy[0, 1] = np.nan
        downstream = dict(end=dict(bounds_mm=[4., 8.], expected_count=0))
        all_planes, tail = self.compare(xy, w, self.survey, downstream)
        self.assertIn("reappears", all_planes["message"])
        self.assertIn("end", tail["intervals"])

    def test_parallel_moments_keep_particle_order_and_support_at_chunk_boundary(self):
        rng = np.random.default_rng(445)
        xy = rng.normal(size=(64, 32000, 2)).astype(np.float32).swapaxes(0, 1)
        w = rng.random(len(xy))
        xy[::8, 32:] = np.nan
        cache = rc.CrossoverMoments(xy, w)
        with patch("numba.get_num_threads", return_value=2):
            rc.sampled_relative_crossover_report(np.arange(64.), xy, w, regions=self.survey, cache=cache)
        for center in (1, 30, 31, 32, 33, 62):
            live = np.isfinite(xy[:, center+1, 0])
            weights = w[live] / w[live].sum()
            for index, actual in enumerate(cache.triples[center], start=center-1):
                x, y = xy[:, index].T
                points = np.column_stack((x[live], y[live])).astype(float)
                points -= weights @ points
                expected = points.T @ (weights[:, None] * points)
                self.assertEqual(actual.tobytes(), expected.tobytes())

    def test_reuse_is_limited_to_matching_history_and_identical_live_ids(self):
        xy = np.ones_like(self.xy)
        weights = np.array([1., 2., 3., 4.])
        cache = rc.CrossoverMoments(xy, weights)
        with patch.object(rc, "_covariance", wraps=rc._covariance) as cov:
            for _ in range(3):
                rc.sampled_relative_crossover_report(self.z, xy, weights, regions=self.survey, cache=cache)
            self.assertEqual(cov.call_count, len(self.z))
        for path, w in ((xy.copy(), weights), (xy, weights.copy())):
            with self.assertRaises(ValueError):
                rc.sampled_relative_crossover_report(self.z, path, w, regions=self.survey, cache=cache)
        xy[-1, 5:] = np.nan
        with patch.object(rc, "_covariance", wraps=rc._covariance) as cov:
            rc.sampled_relative_crossover_report(self.z, xy, weights, regions=self.survey,
                                                 cache=rc.CrossoverMoments(xy, weights))
            # The stop changes both overlapping covariances for the center at z=4.
            self.assertEqual(cov.call_count, len(self.z)+2)
