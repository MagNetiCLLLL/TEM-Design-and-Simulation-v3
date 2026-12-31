"""Independent winding-law checks for exact-stage and continuous gun grids."""

import unittest
from types import SimpleNamespace

import numpy as np

from temsim.physics.annular_coil_potential import AnnularCoilPotential
from temsim.physics.axis_field_interpolation import njit
from temsim.physics.compiled_copper_instrument import pack_copper_instrument_sources
from temsim.physics.copper_coil_field_provider import CopperCoilAssemblyPotential
from temsim.physics.frozen_copper_coil_field import FrozenCopperCoilField


def windings(turns=500.0):
    first = AnnularCoilPotential("C1", 0.021, 0.026, 0.008, turns, 0.5, quadrature_order=6)
    second = AnnularCoilPotential("C2", 0.015, 0.023, 0.013, -137.0, 0.65, quadrature_order=6)
    pair = CopperCoilAssemblyPotential("pair", (first, second))
    return (SimpleNamespace(provider=FrozenCopperCoilField(pair), known_zero=False),)


def direct(source, positions):
    return sum(coil.field_at_global_positions_t(positions) for coil in source[0].provider.potential.coils)


@unittest.skipIf(njit is None, "Native execution is optional")
class AxisGridTests(unittest.TestCase):
    def test_signed_loop_sum_at_actual_rk_planes_and_off_axis(self):
        from temsim.physics.coil_axis_grid import axis_b, axis_grid

        source = windings()
        pack = pack_copper_instrument_sources(source)
        centres = np.array([0.27, 0.48, 0.5, 0.51, 0.65, 0.82])
        z = np.repeat(centres, 5)
        z[1::5] = np.nextafter(centres, -np.inf)
        z[2::5] = np.nextafter(centres, np.inf)
        grid = axis_grid(pack, z)
        self.assertIs(grid, axis_grid(pack, z.copy()))
        # Sweep all four radial truncations and include points where the
        # reference uses complete elliptic integrals rather than axis series.
        radius = np.tile([0.0, 0.004, 0.08, 0.23, 0.40], len(centres)) / grid[0]
        points = np.column_stack((0.6 * radius, -0.8 * radius, z))
        rows = np.array([axis_b(x, y, i, grid) for i, (x, y, _) in enumerate(points)])
        self.assertTrue(rows[:, 0].all())
        np.testing.assert_allclose(rows[:, 1:], direct(source, points), rtol=2.0e-11, atol=2.0e-15)
        self.assertFalse(axis_b(0.46 / grid[0][0], 0.0, 0, grid)[0])
        with self.assertRaises(ValueError):
            axis_grid(pack, np.array([0.0, np.nan]))

    def test_identity_includes_currents_and_individual_planes(self):
        from temsim.physics.coil_axis_grid import axis_b, axis_grid

        left, right = (pack_copper_instrument_sources(windings(value)) for value in (500.0, 501.0))
        z = np.array([0.45, 0.5])
        a = axis_grid(left, z)
        b = axis_grid(right, z)
        self.assertNotEqual(axis_b(0.0, 0.0, 1, a)[-1], axis_b(0.0, 0.0, 1, b)[-1])
        z[-1] = np.nextafter(z[-1], np.inf)
        self.assertIsNot(a, axis_grid(left, z))

    def test_gun_table_against_windings_and_domain_miss(self):
        from temsim.physics.round_tables import gun_table_field, pack_gun_table

        source = windings()
        table = pack_gun_table(source)
        self.assertIsNotNone(table)
        z = np.linspace(0.0, 0.45, 51)
        x = np.linspace(-0.005, 0.005, len(z))
        points = np.column_stack((x, 0.25 * x, z))
        rows = np.array([gun_table_field(*p, *table) for p in points])
        self.assertTrue(rows[:, 0].all())
        np.testing.assert_allclose(rows[:, 1:], direct(source, points), rtol=2.0e-11, atol=2.0e-15)
        self.assertFalse(gun_table_field(0.0081, 0.0, 0.4, *table)[0])
        self.assertFalse(gun_table_field(0.0, 0.0, 0.465, *table)[0])
        self.assertIsNone(pack_gun_table(source, end_m=0.5))
