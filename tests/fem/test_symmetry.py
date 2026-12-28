"""Exercise diagnostic controls including failures hidden at a final observation plane."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import symmetry as s
from temsim.fem.profiles import default_fem_profile, load_profile


class SymmetryTests(unittest.TestCase):
    def test_winding_harmonics_and_rotation(self):
        t = np.arange(16)*np.pi/8
        round_field = np.zeros((2, 2, 16, 3))
        round_field[..., 2] = 3.
        round_field[:, 1, :, 0] = 2*np.cos(t)
        round_field[:, 1, :, 1] = 2*np.sin(t)
        hexapole = np.zeros_like(round_field)
        hexapole[:, 1, :, 0] = np.cos(2*t)
        hexapole[:, 1, :, 1] = -np.sin(2*t)
        mixed = round_field+hexapole
        np.testing.assert_allclose(s.single_order(mixed, 0), round_field, atol=1.e-14)
        np.testing.assert_allclose(s.single_order(mixed, 3), hexapole, atol=1.e-14)
        t = dict(polar_field_T=mixed, field_sha=np.array("original"))
        other = s.rotate_table(t)
        np.testing.assert_allclose(other["polar_field_T"], round_field-hexapole, atol=1.e-14)
        self.assertNotEqual(str(other["field_sha"]), str(t["field_sha"]))
        np.testing.assert_array_equal(t["polar_field_T"], round_field+hexapole)

    def test_mid_path_error_survives_coincident_endpoints(self):
        a = np.array([[0., 0., 1.], [.01, .03, 2.], [0., 0., 3.]])
        b = a*np.array([-1., -1., 1.])
        b[1, 1] += 1.e-6
        self.assertAlmostEqual(s.pair_error(a,b)["max_nm"], 1.)
        self.assertEqual(s.pair_error(a,b)["z_mm"], 2.)
        self.assertEqual(s.pair_error(a,b,until_mm=2.)["max_nm"], 0.)
        with self.assertRaisesRegex(ValueError, "integration steps"):
            s.pair_error(a, b[:-1])

    def test_reject_leakage_in_tracking_field(self):
        profile = load_profile(default_fem_profile())
        table = s.load_bore_table(profile, "gun")
        field = table["polar_field_T"].copy()
        field[20, 1, 3, 0] += 1.e-5
        with patch.object(s, "load_bore_table", return_value=dict(table, polar_field_T=field)):
            with self.assertRaisesRegex(ValueError, "bounded winding"):
                s.audit_field(profile)

    def test_check_compares_both_rotated_pair_members(self):
        def mock_trace(emissions, diagnostic=None, **kwargs):
            results = []
            for i, e in enumerate(emissions):
                path = np.array([[0., 0., 1.], [0., 0., 2.], [0., 0., 3.]])
                if diagnostic == "rotated" and i == 0:
                    path[1, 0] = 1.e-6
                results.append((path, dict(outcome="reached_specimen", component="specimen_upper_surface",
                                            final_energy_ev=3.e5, field_sha256="model",
                                            emission=dict(polar_deg=e.polar_deg, azimuth_deg=e.azimuth_deg))))
            return results
        with (patch.object(s, "trace_electrons", side_effect=mock_trace),
              patch.object(s, "audit_field", return_value=dict(max_forbidden_T=0., first_odd_window_mm=2.5,
                                                              windings=[]))):
            result = s.check_symmetry()
        self.assertFalse(result["passed"])
        self.assertEqual(len(result["pairs"]), 8)
        self.assertIn("position residual", result["issues"][0])
        json.dumps(result, allow_nan=False)
