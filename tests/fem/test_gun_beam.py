"""CPU fixtures for weighted gun diagnostics and emitter-to-column continuity."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.gun_beam import GunTrace, beam_metrics
from temsim.physics.fei_tip_transport import REST_EV
from tools.nanoprobe_total_field.gun_diagnostics import current_balance


class ExitMeasurements(unittest.TestCase):
    def setUp(self):
        self.states = np.zeros((2, 10))
        self.states[:, 0] = [1e-6, -3e-6]
        self.states[:, 2] = .45
        self.states[:, 3] = [.001, -.003]
        self.states[:, 5] = 1.
        self.states[:, 6] = [4e-9, 8e-9]
        self.weights = np.array([3., 12., 1.])
        self.ids = np.array([0, 2])

    def test_absolute_current_and_weighted_containment(self):
        m = beam_metrics(self.states, self.weights, self.ids)
        self.assertEqual((m["survivors"], m["exit_nA"], m["transmission"]), (2, 4000., .25))
        self.assertAlmostEqual(m["effective_rays"], 1.6)
        np.testing.assert_allclose(m["centroid_um"], [0., 0.])
        self.assertAlmostEqual(m["d50_um"], 2.)
        self.assertAlmostEqual(m["d95_um"], 6.)
        self.assertAlmostEqual(m["divergence_mrad"]["p50"], 1000*np.arctan(.001))
        self.assertAlmostEqual(m["position_slope_correlation"][0], 1.)
        self.assertIsNone(m["position_slope_correlation"][1])
        self.assertAlmostEqual(m["time_of_flight_ns"]["mean"], 5.)
        self.assertAlmostEqual(m["kinetic_eV"]["mean"],
                               REST_EV*(.75*np.sqrt(2.000001)+.25*np.sqrt(2.000009)-1.))
        json.dumps(m, allow_nan=False)

    def test_reject_wrong_ids_mixed_planes_and_backward_motion(self):
        for ids in (np.array([2, 0]), np.array([1, 1]), np.array([0, 3])):
            with self.assertRaises(ValueError):
                beam_metrics(self.states, self.weights, ids)
        for col in (2, 5):
            states = self.states.copy()
            states[1, col] *= -1
            with self.assertRaises(ValueError):
                beam_metrics(states, self.weights, self.ids)

    def test_first_contact_accounts_for_intercepts_and_tip_return(self):
        rows = current_balance(np.array([0, -1, -2]), self.weights, [{"key": "aperture"}])
        self.assertEqual({row["surface"]: row["current_nA"] for row in rows},
                         {"aperture": 3000., "gun_exit": 12000., "tip_return": 1000.})
        for event in (-3, 1):
            with self.assertRaises(ValueError):
                current_balance(np.array([0, -1, event]), self.weights, [{"key": "aperture"}])


class GunDisplay(unittest.TestCase):
    def setUp(self):
        phases = np.zeros((3, 6))
        phases[:, 0] = [1e-6, 2e-6, 3e-6]
        self.events = np.array([-1, 0, -1])
        self.gun = GunTrace(phases, (), (), np.array([[.100, .101, 1e-4, .01]]), .45, .5, self.events)
        self.states = np.zeros((3, 10))
        self.states[:, 0] = phases[:, 0]
        self.states[:, 2] = .45
        self.indices = np.array([0, 2])
        self.selection = np.array([1, 0])
        self.groups = np.array([1, 3])

    def solve(self, phase, electric, magnetic, stops, z, count, step, gun_exit_m):
        np.testing.assert_array_equal(phase, self.gun.phase[[2, 0, 1]])
        self.assertEqual((count, step, gun_exit_m), (3, .5, .45))
        paths = np.zeros((count, len(z), 2))
        paths[-1, z > .1] = np.nan
        paths[:-1, -1] = np.nan
        return self.events[[2, 0, 1]], self.states[[2, 0, 1]], paths

    def test_authoritative_exit_and_no_extension_through_metal(self):
        with patch("temsim.fem.gun_beam.transport", self.solve):
            m = self.gun.paths(self.indices, self.states[self.indices], self.selection, self.groups)
        z = m["gun_z_mm"]
        self.assertTrue(np.all(np.diff(z) > 0))
        np.testing.assert_allclose(z[[0, -1]], [0, 450])
        np.testing.assert_array_equal(m["gun_source_ids"], [2, 0, 1])
        np.testing.assert_array_equal(m["gun_groups"], [3, 1, 0])
        np.testing.assert_allclose(m["gun_xy_mm"][:2, -1, 0], [.003, .001])
        self.assertTrue(np.isnan(m["gun_xy_mm"][2, z > 100]).all())

    def test_inconsistent_exit_state_and_source_order_fail_before_rendering(self):
        with patch("temsim.fem.gun_beam.transport", self.solve):
            exits = self.states[self.indices]
            exits[0, 6] = 1e-9
            with self.assertRaisesRegex(ValueError, "retrace"):
                self.gun.paths(self.indices, exits, self.selection, self.groups)
            with self.assertRaisesRegex(ValueError, "population"):
                self.gun.paths(self.indices[::-1], exits, self.selection, self.groups)
