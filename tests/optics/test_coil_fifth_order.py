"""Independent differential C5 and search checks for the round projector."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import coil_fifth_order as fifth
from tools.nanoprobe_total_field.search_coil_spherical import (
    LENGTH, basis, diffraction_currents, diffraction_match, intervals, observables, search,
)


class FifthOrderTests(unittest.TestCase):
    def test_uniform_half_turn_and_field_reversal(self):
        # At k L = pi, r = sin(alpha)/k * sin(pi/cos(alpha)). The inversion
        # gives C3 = L/2 and C5 = L/8. The rotation change is pi*alpha²/2.
        length = 200.
        z = np.linspace(0., length, 1001)
        for sign in (1., -1.):
            result = fifth.differential(z, np.full_like(z, sign*np.pi/length))
            self.assertAlmostEqual(result["c3_mm"], length/2., places=6)
            self.assertAlmostEqual(result["c5_radial_mm"], length/8., places=5)
            self.assertAlmostEqual(result["c5_tangential_mm"], sign*length*np.pi/4., places=6)
            self.assertAlmostEqual(result["c5_norm_mm"], length*np.hypot(.125, np.pi/4.), places=5)

    def test_measure_uses_post_specimen_total_field_and_checks_integral(self):
        z = np.linspace(0., 200., 1001)
        field = np.full_like(z, np.pi/200./fifth.larmor_factor(300.))
        info = dict(request_sha256="sample", illumination="nano_probe", windings={},
                    camera_angular_response_mm=0., integral_c3_mm=100.)
        # Include upstream samples. The profile also contains a signed ray,
        # which must be kept separate from the magnetic field in tesla.
        profile = info, (None, None, np.r_[0., 0., field], z, np.zeros_like(z), None)
        with patch.object(fifth, "profile", return_value=profile):
            result = fifth.measure("request")
            self.assertEqual(result["request_sha256"], "sample")
            self.assertAlmostEqual(result["c5_radial_mm"], 25., places=5)
            info["integral_c3_mm"] = 50.
            with self.assertRaisesRegex(ValueError, "C3 integral"):
                fifth.measure("request")

    def test_shooting_phase_joins_preserve_the_cubic_trajectory(self):
        z = np.linspace(0., 560., 1001)
        dz = np.diff(z)
        phase = .04*.5*(z[1:]+z[:-1])
        k = .018+.004*np.cos(phase)
        dd = -.004*.04**2*np.cos(phase)
        fourth = -.04**2*dd
        cuts = np.array([0, 193, 413, 736, 1000])
        theta = np.zeros(len(cuts)-1)
        for j in range(len(theta)-1):
            theta[j+1] = intervals(k, dd, dz, cuts, theta)[j, 0]
        segmented = fifth.angular_terms(k, dd, fourth, dz, cuts, theta, LENGTH)
        uninterrupted = fifth.angular_terms(k, dd, fourth, dz, cuts[[0, -1]], np.zeros(1), LENGTH)
        np.testing.assert_allclose(segmented, uninterrupted, rtol=1.e-11)
        c3, _, _ = observables(intervals(k, dd, dz, cuts, theta))
        self.assertAlmostEqual(segmented[0], c3, places=9)

    def test_original_windings_give_consistent_derivatives_in_mm(self):
        from temsim import input_io
        from tools.nanoprobe_total_field.diagnose_coil_waists import setup

        state = setup("nano_probe", projection="imaging")
        z = 1700.+np.array([-.1, 0., .1])
        with input_io.input_scope(state, inherit=False):
            fixed, fields, currents, _ = basis(state, z, include_fourth=True)
        derivatives = fixed+currents @ fields
        self.assertEqual(derivatives.shape, (3, len(z)))
        for lower, higher in zip(derivatives, derivatives[1:]):
            self.assertNotEqual(higher[1], 0.)
            np.testing.assert_allclose(np.diff(lower, n=2)[0]/.1**2, higher[1], rtol=.001)

    def test_diffraction_rescales_only_p1_and_p2(self):
        original = np.arange(1., 10.)
        scaled = diffraction_currents(original, [1, 2, 1, 2, 3], [-.5, .25])
        np.testing.assert_array_equal(scaled[:4], original[:4])
        np.testing.assert_array_equal(scaled[4:6], -.5*original[4:6])
        np.testing.assert_array_equal(scaled[6:], .25*original[6:])
        np.testing.assert_array_equal(original, np.arange(1., 10.))
        with self.assertRaises(ValueError):
            diffraction_currents(original, [1]*5, [1., 1.])

    def test_reverse_quarter_turn_selects_positive_camera_length(self):
        # A uniform round field with k=1/L transports (0, 1) to (L, 0)
        # after four complete half turns and a final quarter turn.
        n = 1000
        k = np.full(n, 1./LENGTH)
        h = np.full(n, 4.5*np.pi*LENGTH/n)
        angles = np.arange(5)*.9*np.pi
        rows = intervals(k, 0.*k, h, np.arange(6)*200, angles)
        np.testing.assert_allclose(diffraction_match(rows, angles[1:]), 0., atol=2.e-12)
        rows[-1, 0] -= np.pi
        self.assertAlmostEqual(diffraction_match(rows, angles[1:])[-2], -np.pi)

    def test_reject_invalid_sampling_and_search_bounds(self):
        z = np.arange(7.)
        for axis in (z[::-1], z[:5], np.r_[z, 6.], np.r_[z, np.inf]):
            with self.assertRaises(ValueError):
                fifth.differential(axis, axis)
        for options in ({"c5_weight": -1.}, {"c5_weight": np.nan},
                        {"c5_limit": 0.}, {"diffraction_ratios": [1., np.nan]},
                        {"diffraction_ratios": [.7]}, {"ol_limit": 0.}, {"relay_limit": np.inf}):
            with self.assertRaises(ValueError):
                search(None, 4000., **options)

    def test_comparison_uses_magnitude_and_checks_windings(self):
        baseline = dict(illumination="nano_probe", c3_mm=10., c5_radial_mm=-20.,
                        c5_tangential_mm=0., c5_norm_mm=20.,
                        windings={"P2": dict(geometry_sha256="one", turns=12, source_annuli=3)})
        active = dict(baseline, c5_radial_mm=5., c5_norm_mm=5.)
        result = fifth.compare(baseline, active)
        json.dumps(result, allow_nan=False)
        reduction = result["reduction_in_magnitude_percent"]
        self.assertEqual(reduction["c5_radial_mm"], 75.)
        self.assertIsNone(reduction["c5_tangential_mm"])
        with self.assertRaisesRegex(ValueError, "illumination"):
            fifth.compare(baseline, dict(active, illumination="micro_probe"))
        for key in ("geometry_sha256", "turns", "source_annuli"):
            changed = deepcopy(active)
            changed["windings"]["P2"][key] = None
            with self.assertRaisesRegex(ValueError, key):
                fifth.compare(baseline, changed)
