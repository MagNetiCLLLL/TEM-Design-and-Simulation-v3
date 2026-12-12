"""Check mode-specific FEM crossover references without loading field tables."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.optics import relative_crossovers as crossovers
from temsim.paths import OPERATING_MODE_CONFIG_ROOT


class FEMCrossoverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = OPERATING_MODE_CONFIG_ROOT / "hard_edge_fem/nanoprobe/magnetic-input.json"
        cls.geometry = json.loads(path.read_text(encoding="utf-8"))
        cls.args = dict(geometry=cls.geometry, gun_exit_mm=450., surface_mm=1599.1999975, c2_aperture_mm=765.)

    def test_large_angle_changes_only_the_c2_c3_count(self):
        normal = crossovers.fem_regions(**self.args)
        large = crossovers.fem_regions(**self.args, large_angle=True)
        self.assertEqual(normal, crossovers.fem_regions(**self.args, large_angle=False))
        self.assertEqual(sum(row["expected_count"] for row in normal.values()), 4)
        self.assertEqual(normal["c2_to_c3"]["expected_count"], 0)
        self.assertEqual(large["c2_to_c3"]["expected_count"], 1)
        normal["c2_to_c3"]["expected_count"] = 1
        self.assertEqual(normal, large)

    def test_same_five_waists_pass_only_large_angle(self):
        # A four-ray circular bundle with minima away from all boundaries.
        z = np.arange(450., 1601., 5.)
        waist = np.array([600., 800., 1020., 1210., 1450.])
        radius = (1. + np.min(abs(z[:, None] - waist), axis=1)) * 1.e-6
        xy = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])[:, None] * radius[:, None]
        with patch.object(crossovers, "fem_relay_diagnostics", return_value={}):
            normal = crossovers.fem_relative_crossover_report(z, xy, np.ones(4), **self.args)
            large = crossovers.fem_relative_crossover_report(z, xy, np.ones(4), **self.args, large_angle=True)
        self.assertEqual(normal["status"], "FAIL")
        self.assertEqual(normal["intervals"]["c2_to_c3"]["waist_z_mm"], [800.])
        self.assertEqual(large["status"], "PASS")

    def test_microprobe_uses_reference_planes_and_counts_repeated_interval(self):
        regions = crossovers.fem_microprobe_regions(**self.args)
        expected = [(500., 650., 1), (650., 765., 1), (1166.35, 1186.35, 1),
                    (1331.75, 1346.3, 1), (1522.5, self.args["surface_mm"], 2)]
        actual = [(*row["bounds_mm"], row["expected_count"]) for row in regions.values() if row["expected_count"]]
        np.testing.assert_allclose(actual, expected, rtol=0., atol=1.e-9)
        spans = [row["bounds_mm"] for row in regions.values()]
        self.assertEqual(spans[0][0], 450.)
        self.assertTrue(all(left[1] == right[0] for left, right in zip(spans, spans[1:])))

    def test_microprobe_follows_solved_origin_and_aperture(self):
        shifted = dict(self.geometry, recipe=dict(self.geometry["recipe"], gun_exit_from_tip_mm=470.))
        regions = crossovers.fem_microprobe_regions(shifted, 470., 1619.1, 784.)
        self.assertEqual(regions["condenser_lens_2_to_condenser_aperture_2"]["bounds_mm"], [670., 784.])
        for fn in (crossovers.fem_regions, crossovers.fem_microprobe_regions):
            with self.assertRaisesRegex(ValueError, "different origins"):
                fn(shifted, 450., 1599.1, 765.)
            with self.assertRaisesRegex(ValueError, "C2 aperture"):
                fn(shifted, 470., 1619.1)
