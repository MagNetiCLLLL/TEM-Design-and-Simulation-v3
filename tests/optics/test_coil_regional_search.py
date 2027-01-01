"""Regional C3 and relative Larmor image heights in the optional design search."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import search_coil_spherical as search


class RegionalShootingTests(unittest.TestCase):
    def test_reporting_knots_are_exact_and_leave_shooting_cuts_intact(self):
        for pitch in (.65, 1.13):
            z, cuts, stations = search.design_grid(pitch, True)
            np.testing.assert_array_equal(z[cuts], search.BREAKS_MM)
            np.testing.assert_array_equal(z[stations], [1900., 1981.9, 2066.9, 2246.9, 2348.15,
                                                        2449.4, 2586.9, 2986.65])
            self.assertTrue(np.all((np.diff(z) > 0.) & (np.diff(z) <= pitch+1.e-12)))
            old, old_cuts, unused = search.design_grid(pitch, False)
            np.testing.assert_array_equal(old[old_cuts], search.BREAKS_MM)
            np.testing.assert_array_equal(np.diff(old_cuts), np.ceil(np.diff(search.BREAKS_MM)/pitch))
            self.assertEqual(len(unused), 0)

    def test_uniform_solenoid_preserves_amplitude_to_fourth_power_and_unbroken_height(self):
        z, cuts, stations = search.design_grid(.65, True)
        dz = np.diff(z)
        # k*LENGTH differs from one, so normalizations at the cuts are nontrivial.
        rate = 5.*np.pi/(z[-1]-z[0])
        k = np.full_like(dz, rate)
        theta = np.zeros(len(cuts)-1)
        for j in range(len(theta)-1):
            theta[j+1] = search.intervals(k, k*0., dz, cuts, theta)[j, 0]
        rows, samples = search._march(k, k*0., dz, cuts, theta, stations)
        distance = z[stations]-z[0]
        np.testing.assert_allclose(samples[:, 0], distance/2., rtol=1.e-11)
        np.testing.assert_allclose(samples[:, 1], np.cos(rate*distance), atol=1.e-11)
        np.testing.assert_allclose(search.camera_transfer(k, dz), [-1., 0.], atol=1.e-10)
        windows, ratios = search.regional_metrics(samples)
        total, _, _ = search.observables(rows)
        np.testing.assert_allclose(windows, [.5*180., .5*(2348.15-1981.9), .5*(2986.65-1900.), total])
        np.testing.assert_allclose(ratios, abs(np.cos(rate*distance[[3, 5, 6]])), atol=1.e-11)

    def test_cancellation_and_negative_camera_gain_keep_independent_sign_conventions(self):
        samples = np.array([[1., 0.], [2., 0.], [4., 0.], [3., -1.], [2., 0.],
                            [2., 2.], [2., -3.], [5., -20.]])
        windows, ratios = search.regional_metrics(samples)
        np.testing.assert_array_equal(windows, [-1., 0., 4., 5.])
        np.testing.assert_allclose(ratios, [.05, .10, .15])
        for bad in (np.nan, 0.):
            samples[-1, 1] = bad
            with self.assertRaises(ValueError):
                search.regional_metrics(samples)

    def test_forward_position_ray_seeds_reverse_diffraction_in_asymmetric_intervals(self):
        # For k = 1/LENGTH, the forward phase advances uniformly from pi/2.
        h = np.full(1000, 4.5*np.pi*search.LENGTH/1000.)
        k = np.full_like(h, 1./search.LENGTH)
        cuts = np.array([0, 135, 341, 512, 892, 1000])
        np.testing.assert_allclose(search.camera_transfer(k, h), [0., search.LENGTH], atol=1.e-10)
        phases = search.diffraction_phases(k, k*0., h, cuts)
        reverse = search.intervals(k, k*0., h, len(h)-cuts[::-1], np.r_[0., phases])
        np.testing.assert_allclose(search.diffraction_match(reverse, phases), 0., atol=2.e-11)

    def test_regional_caps_and_failed_constraints_are_visible_in_report(self):
        # Use the installed fields at a deliberately unmatched gain.
        from tools.nanoprobe_total_field.diagnose_coil_waists import setup

        state = setup("nano_probe", projection="imaging")

        def identity_minimize(fun, x, **kwargs):
            self.assertTrue(np.isfinite(fun(x)))
            return SimpleNamespace(x=x.copy(), success=False, nit=0, message="unchanged test seed")

        with patch.object(search, "minimize", side_effect=identity_minimize):
            report = search.search(state, 4000., 1.3, 1600., 2250., c5_limit=17.,
                                   diffraction_ratios=[.35, .81], regional=True, c5_radial_max=-16.)
        self.assertEqual(report["c5_radial_max_mm"], -16.)
        self.assertGreaterEqual(report["max_limit_violation"], (report["estimated_c5_radial_mm"]+16.)/17.)
        for bad in (-17.1, np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "radial ceiling"):
                search.search(state, 4800., c5_limit=17., c5_radial_max=bad)
        json.dumps(report, allow_nan=False)
        self.assertFalse(report["constraints_met"])
        self.assertGreater(report["max_equality_residual"], 1.e-6)
        self.assertEqual(report["p1_p2_limit_nt"], [3.59, .958])
        self.assertEqual(report["diffraction"]["p1_p2_limit_nt"], [1.303, .85])
        self.assertEqual(report["diffraction"]["switch_limit_nt"], 2.39)
        self.assertEqual(report["diffraction"]["p1_p2_limit_a"], [800., 1650.])
        regional = report["regional"]
        self.assertEqual(regional["angular_response_limit_mm"][0], 65.85)
        self.assertEqual(regional["height_ratio_limit"], {"P1": .0085, "P2": .062, "DPA": .1455})
        self.assertAlmostEqual(regional["signed_c3_mm"]["specimen_to_camera"], report["estimated_c3_mm"])
        self.assertEqual(regional["absolute_c3_limit_mm"]["IL_to_P1"], .03072)
        self.assertEqual(regional["position_transfer"]["camera"], regional["direct_camera"]["a"])
        self.assertAlmostEqual(max(map(abs, regional["equality_residuals"])), report["max_equality_residual"])
