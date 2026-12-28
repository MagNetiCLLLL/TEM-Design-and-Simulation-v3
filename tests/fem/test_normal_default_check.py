"""Geometric, vacuum-wave and detector evidence remain separate."""
import unittest

import numpy as np

from temsim.fem import normal_default
from temsim.fem.profiles import load_profile
from tools.nanoprobe_total_field.normal_default_check import _line, measure


class NormalCheckTests(unittest.TestCase):
    def test_shifted_sampled_peaks_do_not_replace_the_nominal_test(self):
        image = np.ones((17, 17), int)
        image[8, [4, 5, 8, 12, 13]] = [50, 100, 10, 40, 90]
        line = _line(np.arange(-8, 9)*.017, image)
        self.assertFalse(line["nominal_columns_both_local_maxima"])
        self.assertEqual(line["peak_is_local_maximum"], [True, True])
        self.assertAlmostEqual(line["peak_spacing_pm"], 136.)
        np.testing.assert_allclose(line["peak_offset_pm"], [17., 17.])
        self.assertAlmostEqual(line["midpoint_dip_relative_to_weaker_column"], .75)
        self.assertAlmostEqual(line["midpoint_dip_relative_to_weaker_sampled_peak"], 1.-10/90)

    def test_archived_channels_and_wave_currents_match_the_measured_arrivals(self):
        directory = normal_default.preview_dir()
        check = directory.parent/"check_100k"
        result = measure(directory, check)
        saved = load_profile(check/"analysis.json")
        self.assertEqual(result["haadf"], saved["haadf"])
        self.assertEqual(result["waves"], saved["waves"])
        self.assertEqual(result["geometric_screen"], saved["geometric_screen"])
        source = load_profile(directory/"result.json")
        self.assertEqual(sum(r["arrivals"] for r in result["geometry"]["batches"]), source["sample"])
        self.assertAlmostEqual(sum(r["contribution_pA"] for r in result["geometry"]["batches"]),
                               source["sample_nA"]*1e3)
        self.assertEqual(result["haadf"]["audit"]["status"], "PASS")
        self.assertEqual(result["haadf"]["audit"]["pixels"], 17**2)
        self.assertEqual(result["haadf"]["wave"]["modes"], 3)
        self.assertEqual(set(result["waves"]), {"16", "128"})
        for key in ("tangent_r2", "energy_slope_incremental_r2"):
            self.assertAlmostEqual(result["geometry"][key], saved["geometry"][key], places=8)
