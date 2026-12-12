"""Synthetic mode scans use no archived fields and do not retrace a gun."""
import unittest

import numpy as np
from scipy.constants import c, e, m_e

from tools.nanoprobe_total_field.mode_projection import _field_basis, compare_mode, crossings, current_grid


class ModeProjectionTests(unittest.TestCase):
    def test_constant_field_focus_and_opposed_current_cancellation(self):
        energy = 300000.
        # Unit input height and 0.1/mm slope give a pi/4 phase shift for k = 0.1/mm.
        factor = 1.e-3 * c / (2 * np.sqrt(energy * (energy + 2*m_e*c*c/e)))
        z = np.linspace(10., 90., 17)
        fields = np.zeros((3, len(z)))
        fields[1:] = .1/factor
        before = fields.copy()
        expected = 10 + np.pi * np.array([.75, 1.75]) / .1
        for steps in (1, 3):
            positive, opposite, cancelled = crossings(
                z, fields, [[1., 0.], [0., -1.], [1., -1.]], energy, 0., steps)
            np.testing.assert_allclose(positive, expected, atol=1.e-10)
            np.testing.assert_allclose(opposite, expected, atol=1.e-10)
            self.assertEqual(cancelled, [])
        np.testing.assert_array_equal(fields, before)

    def test_open_intervals_and_early_priority(self):
        regions = {"c1_to_c2": dict(bounds_mm=[1, 2], expected_count=1),
                   "c2_to_c3": dict(bounds_mm=[2, 3], expected_count=1),
                   "c3_to_adl": dict(bounds_mm=[4, 5], expected_count=1)}
        samples = np.array([[-10., 0.], [-10., 0.], [-9., 1.], [-10., 1.]])
        roots = [[1.5, 2., 4.5], [1.5, 2., 4.5], [1.4, 2.4, 3.5], [1.6, 2.7, 3.5]]
        report = compare_mode(regions, samples, roots, samples[0])
        self.assertEqual(report["early_matches"], 2)
        self.assertEqual(report["full_matches"], 0)
        self.assertEqual(report["status"], "no_sampled_match")
        self.assertEqual(report["selected"]["current_A"], [-10., 1.])
        self.assertEqual(report["baseline"]["intervals"]["c2_to_c3"]["count"], 0)
        self.assertEqual(report["selected"]["intervals"]["c2_to_c3"]["positions_mm"], [2.7])
        regions["c2_to_c3"]["expected_count"] = 0
        self.assertEqual(compare_mode(regions, samples, roots, samples[0])["full_matches"], 1)

    def test_micro_includes_zero_intervals_and_repeated_landmark(self):
        fields = {"start": dict(bounds_mm=[0, 1], expected_count=0),
                  "first": dict(bounds_mm=[1, 2], expected_count=1),
                  "second": dict(bounds_mm=[2, 3], expected_count=1),
                  "double": dict(bounds_mm=[3, 4], expected_count=2)}
        samples = np.array([[-10., 0.], [-10., 0.], [-9., 1.]])
        roots = [[1.3], [.5, 1.5, 2.5], [1.3, 2.6, 3.1, 3.7]]
        report = compare_mode(fields, samples, roots, samples[0])
        self.assertEqual(report["early_matches"], 1)
        self.assertEqual(report["full_matches"], 1)
        self.assertEqual(report["selected"]["intervals"]["double"]["count"], 2)

    def test_only_round_currents_in_the_selected_window_scope(self):
        class SyntheticWindow:
            currents = {"C1": -10, "C2": 0, "C3": 3, "HP": 20}

            def summary(self):
                return {"residual_fraction": .001}

            def axial(self, updates, *, residual_fraction, smoothing_mm):
                values = dict(self.currents, **updates)
                return np.array([sum(values.values()), residual_fraction])

        sources = {key: {"kind": "hexapole" if key == "HP" else "round"}
                   for key in SyntheticWindow.currents}
        for scope, fixed in (("pair", .001), ("all", .1)):
            basis = _field_basis(SyntheticWindow(), ["C1", "C2"], sources, .1, 0., scope)
            np.testing.assert_allclose(basis, [[3., fixed], [1., .1], [1., .1]])

    def test_grid_and_validation(self):
        self.assertEqual(current_grid(.5).shape, (1681, 2))
        for step in (0., .001, .3, np.nan):
            with self.assertRaises(ValueError):
                current_grid(step)
        for initial, subdivisions in ((10., 2), (0., 0), (np.nan, 1)):
            with self.assertRaises(ValueError):
                crossings([10., 11.], np.zeros((3, 2)), [[1., 0.]], 300000., initial, subdivisions)
        with self.assertRaisesRegex(ValueError, "phase advance"):
            crossings([10., 11.], np.ones((3, 2))*100, [[1., 0.]], 300000., 0., 1)
