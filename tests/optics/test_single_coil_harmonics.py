"""Checks for the retained single-particle copper/deflector field path."""
from unittest import TestCase, skipIf
from unittest.mock import patch

import numpy as np

from temsim.physics.compiled_copper_instrument import njit


@skipIf(njit is None, "Compiled winding kernels unavailable")
class LocalWindingTests(TestCase):
    @staticmethod
    def _asymmetric():
        rng = np.random.default_rng(4789)
        nodes = rng.uniform(-.009, .009, (384, 3)) + [.020, 0., 1.]
        weights = rng.normal(0., 2.e-8, nodes.shape)
        return nodes, weights, np.empty((0, 11)), False

    def test_full_azimuth_and_curl_against_direct_biot_savart(self):
        from temsim.physics.single_coil_fields import _unit_fields
        from temsim.physics.single_coil_harmonics import _expand, _evaluate

        nodes, weights, geometry, axis_zero = packed = self._asymmetric()
        scale = float(np.min(np.linalg.norm(nodes-[0., 0., 1.], axis=1)))
        series = _expand(nodes, weights, 1., scale)
        # Include queries at the edge of the acceleration sphere and along
        # all axes. Asymmetric sources exercise every azimuthal order.
        rng = np.random.default_rng(906)
        directions = np.vstack([np.eye(3), -np.eye(3), rng.normal(size=(16, 3))])
        for direction in directions:
            point = direction*(.07*scale/np.linalg.norm(direction))+[0., 0., 1.]
            ok, a, b = _unit_fields(point, packed)
            self.assertTrue(ok)
            actual = _evaluate(point, 1., scale, series)
            np.testing.assert_allclose(actual, np.r_[a, b], rtol=1.e-12, atol=2.e-16)

    def test_cache_key_and_domain_guards(self):
        from temsim.physics.single_coil_fields import _unit_fields
        from temsim.physics.single_coil_harmonics import unit_sampler

        nodes, weights, geometry, axis_zero = self._asymmetric()
        point = np.array([.00005, -.0001, 1.])
        calls = []

        def direct(p, packed):
            calls.append(p.copy())
            return _unit_fields(p, packed)

        for sign in (1., -1., 1.):
            pack = nodes.copy(), sign*weights, geometry, axis_zero
            fields = unit_sampler(pack, direct)
            _, a, b = fields(point)
            _, ref_a, ref_b = _unit_fields(point, pack)
            np.testing.assert_allclose(a, ref_a, rtol=2.e-13)
            np.testing.assert_allclose(b, ref_b, rtol=2.e-13)
        self.assertEqual(calls, [])
        outside = np.array([.003, .002, 1.])
        _, a, b = fields(outside)
        self.assertEqual(len(calls), 1)
        _, ref_a, ref_b = _unit_fields(outside, pack)
        np.testing.assert_array_equal(a, ref_a)
        np.testing.assert_array_equal(b, ref_b)
        symmetric = unit_sampler((nodes, weights, geometry, True), direct)
        _, a, b = symmetric(np.array([0., 0., 1.]))
        np.testing.assert_array_equal(np.r_[a, b], np.zeros(6))

    def test_scalar_rk_stages_against_explicit_original_windings(self):
        from temsim.column.state_layout import apply_physical_layout_to_state
        from temsim.editable_optics import select_optics_mode
        from temsim.optics.column import default_state
        from temsim.physics import single_coil_fields, single_coil_harmonics
        from temsim.physics.unified_field_particle import build_unified_plan, execute_unified_plan

        state = default_state()
        select_optics_mode(state, "coil")
        apply_physical_layout_to_state(state)

        def trace(plan):
            energy = []
            data = execute_unified_plan(
                state, plan, [1.e-7], [1.e-5], [-1.2e-7], [1.e-5],
                initial_time_s=[1.e-8], return_flight_times=True, energy_output=energy)
            return (*data[:-1], *energy)

        def exact(packed, direct):
            return lambda point: direct(point, packed)

        for start_mm in (450., 1570., 2420.):
            plan = build_unified_plan(state, start_mm, start_mm+1.)
            actual = trace(plan)
            with patch.object(single_coil_fields, "scalar_derivative", lambda *args: (None, 0.)), \
                    patch.object(single_coil_harmonics, "unit_sampler", exact):
                reference = trace(plan)
            for value, target in zip(actual, reference, strict=True):
                np.testing.assert_allclose(value, target, rtol=5.e-13, atol=1.e-17)
