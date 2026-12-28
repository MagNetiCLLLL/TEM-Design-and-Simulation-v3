"""Tests for the dual-gap downstream search on the full-bandwidth Normal source."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.nanoprobe_total_field import dual_gap_fit as fit


class DualGapFitTests(unittest.TestCase):
    def test_training_subset_uses_unique_intact_pairs(self):
        entering = np.delete(np.arange(200), [0, 1, 122, 123])
        ids = fit.select_pairs(entering, 32)
        self.assertEqual(len(np.unique(ids)), 64)
        np.testing.assert_array_equal(entering[ids[::2]] ^ 1, entering[ids[1::2]])
        np.testing.assert_array_equal(ids, fit.select_pairs(entering, 32))
        self.assertFalse(np.array_equal(ids, np.arange(64)))

    def test_export_keeps_the_selected_pair_and_series_objective(self):
        from temsim.fem.normal_default import dual_gap_drives

        profile = fit.nf.load_profile(fit.nf.default_fem_profile())
        amps = np.arange(1., len(fit.nf.SCALES)+1)
        plan = fit.configuration(profile, -7.2, -1.1, amps)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "dual_gap.json"
            path.write_text(json.dumps(plan), encoding="utf-8")
            drives = dual_gap_drives(profile, path)
        self.assertEqual(drives["condenser_lens_1/physical-pack-0"], -7.2)
        self.assertEqual(drives["condenser_lens_2/physical-pack-1"], -1.1)
        self.assertEqual(drives["objective_lens/physical-pack-4"], drives["objective_lens/physical-pack-5"])
        self.assertEqual(len(plan["relay_current_A"]), 16)
        with self.assertRaises(ValueError):
            fit.configuration(profile, -7.2, -1.1, amps[:-1])

    def test_outer_response_matches_finite_difference(self):
        axis = np.arange(-32, 32)*.04
        merit = fit.target_cost(axis)
        rng = np.random.default_rng(1701)
        image = rng.uniform(.5, 1.5, (64, 64))
        image /= image.sum()
        delta = rng.uniform(-1., 1., image.shape)
        delta -= delta.mean()
        delta /= np.linalg.norm(delta)
        h = 1.e-7
        observed = (merit(image+h*delta)[0] - merit(image-h*delta)[0])/(2*h)
        self.assertAlmostEqual(observed, np.sum(merit(image)[1]*delta), places=6)

    def test_subpixel_halo_gradient_matches_centered_step(self):
        n = 96
        axis = (np.arange(n)-n//2)*6.144/n
        r = np.hypot(axis[:, None], axis)
        image = np.exp(-(r/.17)**2) + .0004*np.exp(-((r-1.09)/.12)**2)
        image /= image.sum()
        score = fit.halo_cost(axis, image, core_weight=.71, outer_weight=5.4)
        delta = np.exp(-((r-1.09)/.14)**2)
        delta = delta/delta.sum() - image
        h = 1.e-7
        observed = (score(image+h*delta)[0] - score(image-h*delta)[0])/(2*h)
        self.assertGreater(observed, 0.)
        self.assertAlmostEqual(observed, np.sum(score(image)[1]*delta), places=5)

    def test_reject_missing_legs_and_invalid_budget(self):
        for indices, pairs in (([0, 1, 2], 1), ([1, 2], 1), ([0, 1], 0), ([0, 1], 2)):
            with self.subTest(indices=indices, pairs=pairs), self.assertRaises(ValueError):
                fit.select_pairs(np.array(indices), pairs)
