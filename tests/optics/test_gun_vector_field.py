"""Independent comparison of copper gun SIMD fields and scalar transport."""

import unittest

import numpy as np

from temsim.physics.axis_field_interpolation import njit


@unittest.skipIf(njit is None, "Numba is required for compiled gun transport")
class GunVectorFields(unittest.TestCase):
    @staticmethod
    def table():
        from temsim.physics.round_tables import _LO, _STEP

        rng = np.random.default_rng(2401)
        centers = _LO + _STEP * (.5 + np.arange(28))
        inverse = np.linspace(2., 20., len(centers))
        rows = rng.normal(0., .016, (len(centers), 34, 13))
        cart = rng.normal(0., 1.e-8, (len(centers), 11, 11, 6, 3))
        return centers, inverse, rows, cart

    def test_fields_match_with_station_changes_radial_order_and_tails(self):
        from temsim.physics.gun_vector_field import evaluate
        from temsim.physics.round_tables import gun_table_field

        table = self.table()
        rng = np.random.default_rng(771)
        xyz = rng.uniform(-1.e-4, 1.e-4, (3, 59))
        xyz[2] += table[0][23]
        xyz[2, 8] = table[0][24]
        xyz[0, 17:22] = [.0002, .0005, .001, .003, .005]
        for n in (1, 7, 8, 9, 23, 32, 59):
            work = xyz[:, :n].copy()
            expected = np.array([gun_table_field(x, y, z, *table) for x, y, z in work.T])
            self.assertTrue(expected[:, 0].all())
            evaluate(work, table)
            np.testing.assert_array_equal(work, expected[:, 1:].T)

    def test_guarded_miss_and_bad_expansion(self):
        from temsim.physics.gun_vector_field import evaluate

        table = self.table()
        xyz = np.zeros((3, 16))
        for axis, value in ((0, .01), (2, .1), (2, -.010001)):
            work = xyz.copy()
            work[axis, 7] = value
            with self.assertRaisesRegex(ValueError, "Gun field table miss"):
                evaluate(work, table)
        with self.assertRaisesRegex(ValueError, "Invalid gun expansion"):
            evaluate(xyz, (*table[:-1], table[-1][:-1]))

    def test_discrete_gradient_keeps_the_scalar_momentum_and_positions(self):
        from temsim.physics.gun_closed_batch import _copper, _dg, _pair, _pair_copper, _run, _run_copper

        rng = np.random.default_rng(113)
        table = self.table()
        nodes = np.array([0., .001, .002, .005])
        voltage = np.tile(nodes, (len(nodes), 1)) * 1.e6
        field = ((nodes, nodes, voltage), table)
        phase = rng.uniform(-1.e-24, 1.e-24, (37, 6))
        phase[:, :2] *= 1.e20
        phase[:, 2] = table[0][23] + rng.uniform(-5.e-5, 5.e-5, len(phase))
        phase[:, 5] += 1.e-22

        def solve(work):
            out, stage = np.empty_like(phase), np.empty_like(phase)
            cells = np.zeros((len(phase), 2), dtype=np.int64)
            success = _dg(phase, out, 2.e-15, field, cells, stage, _copper, work)
            self.assertTrue(success)
            return out, cells

        scalar, old_cells = solve(None)
        vector, new_cells = solve(np.empty((7, len(phase))))
        np.testing.assert_array_equal(vector, scalar)
        np.testing.assert_array_equal(new_cells, old_cells)

        # The worker-safe cache entry points must use identical steps and
        # arithmetic, both at crossings and on full integration intervals.
        one = phase[:1].copy()
        np.testing.assert_array_equal(_pair_copper(one, 2.e-15, field), _pair(one, 2.e-15, field, _copper))
        args = (0., 2.e-15, 2, field, .05, np.empty((0, 2)), .5, np.empty((0, 3)), np.empty(0))
        expected = _run(phase.copy(), *args, _copper)
        actual = _run_copper(phase.copy(), *args)
        for left, right in zip(expected, actual, strict=True):
            np.testing.assert_array_equal(left, right)
