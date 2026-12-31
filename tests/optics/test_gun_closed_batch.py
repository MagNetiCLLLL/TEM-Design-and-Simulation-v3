"""Regression coverage for physical source slicing and static gun integration."""

import unittest
from unittest.mock import patch

import numpy as np

from temsim.optics.electron_gun.base import EmissionBundle
from temsim.optics.electron_gun.source import slice_emission
from temsim.optics.electron_gun.tracing import _trace_feg_to_exit
from temsim.physics.axis_field_interpolation import njit


class SourceSliceTests(unittest.TestCase):
    def test_preserve_source_identity_weights_and_surface_coordinates(self):
        ids = np.arange(100000)
        axis = ids * 1.0e-13
        bundle = EmissionBundle(axis, axis, axis, axis, axis, np.full(len(axis), 1.0e-5), ids)
        object.__setattr__(bundle, "surface_position_m", np.column_stack((axis, axis, axis)))
        result = slice_emission(bundle, 99980, 100000)
        np.testing.assert_array_equal(result.ray_id, ids[-20:])
        np.testing.assert_array_equal(result.weight, bundle.weight[-20:])
        np.testing.assert_array_equal(result.surface_position_m, bundle.surface_position_m[-20:])
        result.x_m[0] = 7.0
        self.assertNotEqual(axis[-20], 7.0)
        for limits in [(-1, 4), (7, 7), (100000, 100001)]:
            with self.assertRaises(ValueError):
                slice_emission(bundle, *limits)

    def test_retry_original_bundle_only_for_declined_field_law(self):
        gun, emission = object(), object()
        with patch(
            "temsim.optics.electron_gun.tracing._execute_feg_to_exit",
            side_effect=[ValueError("Gun field table miss"), "accepted"],
        ) as run:
            self.assertEqual(_trace_feg_to_exit(gun, emitted_bundle=emission), "accepted")
            self.assertIs(run.call_args.kwargs["emitted_bundle"], emission)
            self.assertTrue(run.call_args.kwargs["native"])
        with patch(
            "temsim.optics.electron_gun.tracing._execute_feg_to_exit", side_effect=ValueError("bad field")
        ) as run:
            with self.assertRaisesRegex(ValueError, "bad field"):
                _trace_feg_to_exit(gun, emitted_bundle=emission)
            run.assert_called_once()


@unittest.skipIf(njit is None, "Optional native acceleration")
class ClosedBatchTests(unittest.TestCase):
    def test_gates_require_every_particle(self):
        from temsim.physics.gun_closed_batch import _ratio

        phase = np.zeros((4, 6))
        phase[:, 5] = 1.0e-22
        fine = phase.copy()
        fine[:, 2] = 1.0e-5
        self.assertEqual(_ratio(phase, fine, fine), 0.0)
        for col, delta in [(0, 1.1e-13), (2, 1.1e-10), (3, 1.1e-32), (5, 1.1e-28)]:
            trial = fine.copy()
            trial[3, col] += delta
            self.assertGreater(_ratio(phase, trial, fine), 1.0)

    def test_batch_stops_at_possible_contact_or_crossing(self):
        from temsim.physics.gun_closed_batch import _event

        bores = np.array([[0.1, 0.2, 1.0e-6]])
        planes = np.array([0.4])
        start = np.zeros((2, 6))
        end = start.copy()
        end[:, 2] = 0.25
        self.assertFalse(_event(start, end, bores, planes))
        end[1, 0] = 0.001
        self.assertTrue(_event(start, end, bores, planes))
        end[1, 0], end[1, 2] = 0.0, 0.4
        self.assertTrue(_event(start, end, bores, planes))

    def test_direct_and_batched_discrete_gradient_use_same_cayley_update(self):
        from temsim.physics.discrete_gradient import discrete_gradient_update
        from temsim.physics.gun_closed_batch import _update

        for length in (0.0, 1.0e-9, 1.0e-4):
            args = (
                1.0e-6,
                -1.0e-5,
                0.1,
                2.005,
                length * 1.0e-3,
                -1.0e-3 * length,
                length,
                3.0e4,
                4.0e3,
                1.0e6,
                -0.03,
                0.003,
                1.0,
                5.0,
                5.0 + length * 1.0e6,
                1.0e-16,
            )
            np.testing.assert_array_equal(_update(*args), discrete_gradient_update(*args))

    def test_near_axis_round_and_transverse_horner_order(self):
        from temsim.physics.round_tables import _near_round, _near_transverse

        rng = np.random.default_rng(934)
        rows = rng.normal(size=(1, 34, 13))
        cart = rng.normal(size=(1, 11, 11, 6, 3))
        for x, y, z in rng.uniform(-0.0002, 0.0002, size=(20, 3)):
            t, s = z / 0.04, (x * x + y * y) / 0.3**2
            axial = radial = 0.0
            for k in range(6, -1, -2):
                axial = axial * s + np.polynomial.polynomial.polyval(t, rows[0, k])
                radial = radial * s + np.polynomial.polynomial.polyval(t, rows[0, k + 1])
            np.testing.assert_array_equal(_near_round(t, s, rows, 0), (radial, axial))
            target = np.zeros(3)
            for a in range(5, -1, -1):
                v = np.zeros(3)
                for b in range(5 - a, -1, -1):
                    h = np.zeros(3)
                    for c in range(5 - a - b, -1, -1):
                        h = h * z + cart[0, a, b, c]
                    v = v * y + h
                target = target * x + v
            actual = [_near_transverse(x, y, z, cart, 0, j) for j in range(3)]
            np.testing.assert_array_equal(actual, target)
