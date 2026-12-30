"""Native resolution, paired launches, and shift-at-specimen controls."""

import unittest
from unittest.mock import Mock

import numpy as np

from temsim.fem.eels_joint import half_span
from tools.nanoprobe_total_field import eels_stability as stability


class NativeChecks(unittest.TestCase):
    def test_half_span_includes_both_islands(self):
        axis = np.linspace(-0.01, 0.01, 21)
        signal = np.zeros(len(axis))
        signal[[1, 4, 5, 6, 14, 15, 16, 20]] = [4, 6, 8, 6, 8, 10, 5, 7]
        valid = np.arange(len(signal)) != 20
        self.assertAlmostEqual(half_span(axis, signal, valid, axis[15]), 0.012)
        self.assertIsNone(half_span(axis, signal, valid, None))

    def test_antithetic_pairs_are_disjoint_across_repeats(self):
        ids = np.delete(np.arange(4096), [7, 10, 11, 48])
        fold, shifted = stability.partition(ids)
        for a, b in zip((fold, shifted), stability.partition(ids)):
            np.testing.assert_array_equal(a, b)
        self.assertEqual(len(np.unique(fold)), stability.FOLDS)
        for k in range(stability.FOLDS):
            self.assertEqual(shifted[fold == k].sum(), (fold == k).sum() // 2)
            self.assertFalse(np.intersect1d(ids[fold == k] // 2, ids[fold != k] // 2).size)
        with self.assertRaises(ValueError):
            stability.partition([0, 0, 1])

    def test_deep_single_channel_does_not_pass(self):
        axis = (np.arange(801) - 100) * 0.001
        signal = np.full(len(axis), 40.0)
        signal[[100, 600]] = [120, 100]
        signal[350] = 1.0
        peaks = [{"channel": i, "loss_ev": float(axis[i])} for i in (100, 600)]
        lines = [0.0, 0.5]
        score = stability.assess(axis, signal, peaks, lines)
        self.assertTrue(score["resolved"])
        self.assertAlmostEqual(score["median_ratio"], 0.4)
        self.assertFalse(score["sustained"])
        signal[345:356] = 20.0
        signal[350] = 4.0
        score = stability.assess(axis, signal, peaks, lines)
        self.assertTrue(score["sustained"])
        self.assertEqual(len(score["neighborhood_channels"]), 11)
        self.assertAlmostEqual(score["median_ratio"], 0.2)
        self.assertFalse(stability.assess(axis, signal, peaks[:1], lines)["sustained"])
        signal[101] = 0
        self.assertFalse(stability.assess(axis, signal, peaks, lines)["complete_window"])

    def test_calibrant_counts_come_from_landings_with_noise_and_psf(self):
        rng = np.random.default_rng(1472)
        n = 1024
        axis = (np.arange(n) - n // 2 + 0.5) * 0.001
        inputs = {"loss_axis_ev": axis, "calibrated": np.ones(n, dtype=bool)}
        r = {"pitch_um": 14.0, "pixels": n, "active_height_mm": 2.0, "sensor": {"peak_ev": -0.10}}
        x = 14 * np.repeat([-0.1, 0.4], 5000) + rng.normal(0.0, 0.28, 10000)
        xy = np.column_stack([x, np.zeros_like(x)])
        xy[0] = np.nan
        xy[1] = [0.0, 3.0]
        metrics, saved = stability._read(r, inputs, xy, 109)
        self.assertEqual(metrics["hits"], 9998)
        self.assertEqual(saved["hits"].sum(), 9998)
        self.assertTrue(metrics["dominant"]["sustained"])
        self.assertFalse(np.array_equal(saved["hits"], saved["psf_e"]))
        self.assertFalse(np.array_equal(saved["psf_e"], saved["readout_e"]))
        blank, _ = stability._read(r, inputs, xy[:5000], 211)
        self.assertFalse(blank["resolved"])

    def test_upstream_loss_never_generates_a_hit(self):
        beam = Mock()
        beam.trace.return_value = np.array([[0, 0, 0, 0, 1, 2], [1, 0, 0, 0, np.nan, np.nan]]), None
        states = np.zeros((3, 4))
        active = np.array([False, True, True])
        result = stability._trace(beam, [-0.01, 0.01], states, np.ones(3), active)
        self.assertEqual(len(beam.trace.call_args.args[0]), 2)
        np.testing.assert_array_equal(result[1], [1.0, 2.0])
        self.assertTrue(np.isnan(result[[0, 2]]).all())
