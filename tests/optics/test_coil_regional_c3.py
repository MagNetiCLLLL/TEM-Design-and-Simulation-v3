"""Signed spatial accounting on the installed Ideal Coil projection column."""
from copy import deepcopy
import json
import unittest

import numpy as np

from tools.nanoprobe_total_field import coil_regional_c3 as audit
from tools.nanoprobe_total_field.diagnose_coil_waists import setup


class RegionalC3Tests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cuts = audit.planes(setup("nano_probe", projection="imaging"))

    def trace(self, values):
        metadata = dict(planes_mm=self.cuts.copy(), illumination="nano_probe", request_sha256="job",
                        windings={"OL": dict(geometry_sha256="same", turns=1160)}, camera_angular_response_mm=0.)
        nodes = ("specimen", "1900", "DL_IL_midpoint", "IL", "P1", "P1_P2_midpoint", "camera")
        return metadata, np.array([self.cuts[k] for k in nodes]), np.asarray(values, float)

    def test_installed_centers_midpoints_and_winding_edges_are_distinct(self):
        job = self.trace([0., 1., 2., 3., 4., 5., 6.])
        report = audit.compare(job, job)
        np.testing.assert_allclose(report["segments"]["IL_to_P1"]["z_mm"], [2066.9, 2246.9])
        np.testing.assert_allclose(report["windows"]["winding_edges"]["z_mm"], [1985.9, 2300.9])
        np.testing.assert_allclose(report["windows"]["midpoints"]["z_mm"], [1981.9, 2348.15])
        np.testing.assert_allclose(report["windows"]["1900_to_camera"]["z_mm"], [1900., 2986.65])
        self.assertAlmostEqual(report["windows"]["winding_edges"]["baseline_mm"], 4.+54./101.25-2.-4./85.)

    def test_reduction_between_centers_can_hide_larger_upstream_contribution(self):
        old = self.trace([0., 40., 41., 43., 42., 41.5, 41.5])
        new = self.trace([0., 39., 39., 43., 42.5, 42.5, 42.5])
        report = audit.compare(old, new)
        json.dumps(report, allow_nan=False)
        segments = report["segments"]
        center = segments["IL_to_P1"]
        self.assertEqual(center["baseline_mm"], -1.)
        self.assertEqual(center["active_mm"], -.5)
        self.assertEqual(center["change_mm"], .5)
        self.assertEqual(center["reduction_in_magnitude_percent"], 50.)
        self.assertEqual(segments["upstream_of_IL"]["change_mm"], 2.)
        self.assertEqual(report["windows"]["midpoints"]["change_mm"], 3.)
        self.assertIsNone(segments["midpoint_to_camera"]["reduction_in_magnitude_percent"])
        for field in ("baseline_mm", "active_mm", "change_mm"):
            total = sum(row[field] for row in segments.values())
            self.assertEqual(total, report["windows"]["specimen_to_camera"][field])

    def test_reject_mismatched_illumination_or_hardware(self):
        job = self.trace(np.arange(7.))
        for key, value in (("illumination", "micro_probe"), ("planes_mm", {}), ("windings", {})):
            other = deepcopy(job)
            other[0][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                audit.compare(job, other)
        for key in ("geometry_sha256", "turns"):
            other = deepcopy(job)
            other[0]["windings"]["OL"][key] = None
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                audit.compare(job, other)

    def test_reject_missing_camera_nonfinite_or_unsorted_profile(self):
        info, z, cumulative = self.trace(np.arange(7.))
        for grid, values in ((z[:-1], cumulative[:-1]), (z, cumulative*np.nan), (z[::-1], cumulative),
                             (z, cumulative+1.), (z, cumulative[1:])):
            with self.assertRaisesRegex(ValueError, "integral"):
                audit.summarize(info, grid, values)
