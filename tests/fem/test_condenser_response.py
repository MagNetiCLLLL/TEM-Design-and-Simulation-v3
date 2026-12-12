"""Analytic and installed-grid checks for the C1/C2 transfer diagnostic."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.physics.condenser_response import _transport, paraxial_response
from tools.nanoprobe_total_field import condenser_response


class ParaxialTests(unittest.TestCase):
    def setUp(self):
        self.z = np.linspace(.45, .765, 201)
        self.c1 = .01*np.exp(-((self.z-.55)/.015)**2)
        self.c2 = .01*np.exp(-((self.z-.65)/.015)**2)

    def test_constant_field_and_drift(self):
        h = self.z[-1]-self.z[0]
        k = 7.
        end = _transport(self.z, np.full(len(self.z)-1, k))[-1]
        np.testing.assert_allclose(end, [[np.cos(k*h), np.sin(k*h)/k], [-k*np.sin(k*h), np.cos(k*h)]])
        report = paraxial_response(self.z, 0*self.c1, [self.c1, self.c2], 300000.)
        np.testing.assert_allclose(report["nominal"]["aperture_row"], [1., 1.])
        self.assertEqual(report["nominal"]["gun_exit_image_mm"], [])
        self.assertIsNone(report["condition_number"])
        self.assertIsNone(report["compensation"])
        json.dumps(report, allow_nan=False)

    def test_proportional_fields_have_no_independent_response(self):
        row = paraxial_response(self.z, -10*self.c1, [self.c1, 2*self.c1], 300000.)
        self.assertIsNone(row["condition_number"])
        self.assertAlmostEqual(row["compensation"]["c1_A_per_c2_A"], -2.)
        self.assertAlmostEqual(row["compensation"]["residual_fraction"], 0.)
        for key in ("aperture_row", "collimated_focus_mm", "gun_exit_image_mm"):
            np.testing.assert_allclose(row["compensation"]["trial"][key], row["nominal"][key])

    def test_separated_fields_match_central_differences(self):
        h = 1.e-4
        row = paraxial_response(self.z, -10*self.c1-3*self.c2, [self.c1, self.c2], 300000., step_a=h)
        self.assertTrue(np.isfinite(row["condition_number"]))
        values = np.asarray([trial["aperture_row"] for trial in row["perturbations"]])
        np.testing.assert_allclose(row["jacobian_per_A"], (values[2:]-values[:2]).T/(2*h),
                                   rtol=1e-7, atol=1e-9)

    def test_invalid_or_undersampled_grids_fail(self):
        with self.assertRaises(ValueError):
            paraxial_response(self.z[::-1], self.c1, [self.c1, self.c2], 300000.)
        with self.assertRaises(ValueError):
            paraxial_response(self.z, self.c1, [self.c1, self.c2], 0.)
        with self.assertRaisesRegex(ValueError, "Subdivide"):
            _transport(np.array([0., 1.]), np.array([np.pi]))

    def test_active_working_point_and_missing_c2_supplement(self):
        profile = load_profile(default_fem_profile())
        row = condenser_response.diagnose(profile)
        self.assertEqual(row["current_A"][1], 0.)
        self.assertNotEqual(*row["basis_sha256"])
        self.assertGreater(row["c2_foil_mm"], row["gun_exit_mm"])
        self.assertNotIn("status", row)
        json.dumps(row, allow_nan=False)
        with patch("temsim.fem.lens_scan_fields._c2_response", return_value=None):
            with self.assertRaisesRegex(ValueError, "unit field"):
                condenser_response.diagnose(profile)
