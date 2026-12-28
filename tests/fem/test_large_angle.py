"""Large Angle trials preserve the launch, aperture and full transmitted population."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.large_angle import apply_correction, c1_insert
from temsim.fem.illumination import read_lenses
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.paths import bundled_root
from tools.nanoprobe_total_field.large_angle_report import compare


class LargeAngleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        root = bundled_root() / "docs/nanoprobe/data"
        cls.before = root / "installed_c12/nano_probe_large_angle"
        cls.after = root / "large_angle_corrected/nano_probe_large_angle"
        cls.profile = load_profile(default_fem_profile())
        cls.baseline = load_profile(cls.before / "proposal.json")
        cls.corrected = load_profile(cls.after / "proposal.json")
        cls.fit = load_profile(cls.after.parent / "fit.json")

    def test_correction_is_downstream_and_preserves_series_connections(self):
        original = self.baseline["current_A"].copy()
        currents, record = apply_correction(self.profile, original)
        self.assertEqual(original, self.baseline["current_A"])
        self.assertEqual(record, self.corrected["large_angle_correction"])
        self.assertEqual(self.fit["baseline_field_sha256"], self.baseline["field_sha256"])
        self.assertEqual(self.corrected["coupled"], self.baseline["coupled"])
        solved = read_lenses(currents)
        for lens in ("C1", "C2", "C3"):
            self.assertEqual(solved[lens], self.baseline["lenses_A"][lens])
        for key, value in currents.items():
            if key.startswith("objective_lens/"):
                self.assertAlmostEqual(value, self.corrected["current_A"][key], places=7)
            else:
                self.assertEqual(value, self.corrected["current_A"][key])
        self.assertNotEqual(self.corrected["field_sha256"], self.baseline["field_sha256"])

    def test_reject_stale_incomplete_or_unrelated_updates(self):
        amps = self.fit["current_A"]
        for invalid in (dict(reference={}), dict(current_A=amps | {"condenser_lens_1": 0.}),
                        dict(current_A=amps | {"qpolx": np.nan}),
                        dict(current_A={k:v for k,v in amps.items() if k != "qpoly"}),
                        dict(current_A=amps | {"objective_lens/physical-pack-4": 0.})):
            with self.subTest(change=invalid), self.assertRaises(ValueError):
                apply_correction(self.profile, self.baseline["current_A"], self.fit | invalid)

    def test_full_footprint_reduction_at_same_current_and_five_crossovers(self):
        report, _ = compare(self.before, self.after)
        p = report["after"]["geometric_probe"]
        self.assertEqual(p["sample"], 3014)
        self.assertEqual(p["sample_pA"], report["before"]["geometric_probe"]["sample_pA"])
        self.assertAlmostEqual(p["alpha95_mrad"], 35., delta=.5)
        self.assertLess(p["d95_nm"], 1.)
        self.assertLess(p["rms_radius_nm"], .31)
        self.assertGreater(report["before_over_after"]["d95_nm"], 30.)
        self.assertEqual(len(report["after"]["waists_mm"]), 5)

    def test_no_claim_for_changed_survivors_or_weights(self):
        good = {"ray_ids": np.array([2, 3]), "current_uA": np.array([1., 1.])}
        for key in good:
            other = good | {key: good[key]+1}
            with patch("tools.nanoprobe_total_field.large_angle_report._read",
                       side_effect=[({}, good, {}, None), ({}, other, {}, None)]):
                with self.assertRaisesRegex(ValueError, "transmitted identities"):
                    compare(self.before, self.after)

    def test_passive_c1_insert_changes_only_one_bore(self):
        foil = dict(key="C1_aperture", start_m=.4449, stop_m=.4451, inner_m=.0005, outer_m=.003)
        stops = np.array([[.1, .2, .001, .002], [.4449, .4451, .0005, .003]])
        revised, i = c1_insert(stops, foil, 200.)
        self.assertEqual(i, 1)
        np.testing.assert_array_equal(np.argwhere(stops != revised), [[1, 2]])
        self.assertAlmostEqual(revised[i, 2], .0001)
        for diameter in (-1., 0., np.nan, 1001.):
            with self.assertRaises(ValueError):
                c1_insert(stops, foil, diameter)

    def test_independent_launch_set_keeps_every_specimen_hit(self):
        from temsim.fem.projector import trial_trace
        before, first = trial_trace(self.after.parent / "holdout_open", self.profile)
        after, second = trial_trace(self.after.parent / "holdout_c1", self.profile)
        self.assertEqual(before["field_sha256"], self.corrected["field_sha256"])
        self.assertEqual(after["field_sha256"], before["field_sha256"])
        self.assertEqual(after["illumination"]["c1_diameter_um"], 200.)
        self.assertEqual(after["emitted"], 16384)
        self.assertEqual(before["gun_exit"] - after["gun_exit"], 38)
        self.assertEqual(after["sample"], 12112)
        self.assertNotEqual(before["large_angle_crossovers"]["status"], "PASS")
        self.assertEqual(after["large_angle_crossovers"]["status"], "PASS")
        self.assertEqual(after["fixed_current_validation"]["column_waists"], 5)
        self.assertAlmostEqual(after["geometric_probe"]["alpha95_mrad"], 35., delta=.5)
        self.assertLess(after["geometric_probe"]["d95_nm"], 1.3)
        for key in first:
            np.testing.assert_array_equal(first[key], second[key])
