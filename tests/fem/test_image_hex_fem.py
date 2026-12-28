"""Physics checks for the six-pole magnetic circuit and its field reduction."""
import unittest

import numpy as np
from scipy.integrate import trapezoid
from scipy.special import iv

from temsim.fem.image_hex_fem import HexField, _matrix, design, solve_hex
from temsim.magnetic_materials import MU0
from tools.nanoprobe_total_field.image_hex_fem import bore_reduction, layout
from tools.nanoprobe_total_field.image_hex_passive import stiffness


class HexapoleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.field = solve_hex()

    def test_physical_bore_and_solve_residual(self):
        d = design()
        self.assertGreater(d["tip_radius_mm"], 2.88)
        self.assertEqual(d["pole_count"], 6)
        self.assertLess(self.field.relative_residual, 1.e-10)
        self.assertGreater(self.field.unknowns, 10000)
        potential = self.field.potential
        self.assertFalse(np.any(potential[0, :, :]))
        self.assertFalse(np.any(potential[:, -1, :]))
        self.assertFalse(np.any(potential[:, :, -1]))

    def test_profile_has_finite_winding_fringe(self):
        z, g = self.field.profile()
        np.testing.assert_allclose(z, -z[::-1], atol=1.e-12)
        np.testing.assert_allclose(g, g[::-1], atol=1.e-12)
        self.assertTrue(.004 < np.max(g) < .006)
        integral = trapezoid(g, z)
        self.assertTrue(.06 < integral < .08)
        # Longitudinal integration leaves only the zero axial-frequency
        # harmonic. Check directly against the vacuum-cylinder potential.
        radius = 2.5
        projected = -6000.*MU0*trapezoid(self.field.harmonic(radius), self.field.z)/radius**3
        self.assertAlmostEqual(integral/projected, 1., delta=.003)
        self.assertGreater(np.max(abs(g[abs(z) > 25.])), 1.e-11)

    def test_axial_continuation_against_analytic_harmonic(self):
        radius = 2.5
        r = np.linspace(0., 4., 9)
        theta = np.linspace(0., np.pi/6., 65)
        z = np.linspace(0., 10., 101)
        k = np.pi*3./(2.*z[-1])
        psi = np.einsum("i,j,k->ijk", iv(3, k*r), np.cos(3.*theta), np.cos(k*z))
        field = HexField(r, theta, z, psi, 0., 0)
        extended, g = field.profile(radius)
        expected = -3000.*MU0*k**3/48.*np.cos(k*extended)
        np.testing.assert_allclose(g, expected, atol=1.e-13, rtol=1.e-7)

    def test_full_sector_fringe_and_reflections(self):
        a = np.linspace(0., np.pi/6., 5)
        offsets = np.array([-120., -9., 0., 9., 120.])
        values = self.field.bore_components(2.5, a, offsets)
        self.assertGreater(np.linalg.norm(values[:, 0]), 0.)
        np.testing.assert_allclose(values, values[:, ::-1]*[1., 1., -1.], atol=1.e-14)
        np.testing.assert_allclose(values[0, :, 1], 0., atol=1.e-14)
        np.testing.assert_allclose(values[-1, :, 0], 0., atol=1.e-14)
        np.testing.assert_allclose(values[-1, :, 2], 0., atol=1.e-14)
        with self.assertRaises(ValueError):
            self.field.bore_components(2.5, a, np.array([300.]))
        with self.assertRaises(ValueError):
            self.field.harmonic(2.5, 6)
        with self.assertRaises(ValueError):
            self.field.harmonic(design()["tip_radius_mm"])

    def test_transport_reduction_at_small_radius(self):
        check = bore_reduction(self.field)["at_radius_mm"]
        self.assertLess(check["0.13"]["relative_vector_L2"], 1.e-5)
        self.assertLess(check["0.13"]["relative_m9_m15_L2"], 1.e-8)
        self.assertGreater(check["2.0"]["relative_vector_L2"], check["0.13"]["relative_vector_L2"])

    def test_passive_mesh_stiffness_against_single_module_element(self):
        axes = np.array([0., .5, 1.]), np.array([0., .02, .05]), np.array([0., .7, 1.])
        support = [(0., axis[-1]) for axis in axes]
        local = _matrix(axes, support).toarray()
        column = stiffness(axes, np.ones((2, 2)), .05).toarray()
        reorder = np.arange(27).reshape((3, 3, 3)).transpose(0, 2, 1).ravel()
        np.testing.assert_allclose(column, local[reorder][:, reorder], atol=1.e-12)

    def test_magnetic_assembly_clearance(self):
        modules = layout()
        self.assertEqual(len(modules), 7)
        self.assertEqual([m["key"] for m in modules if m["key"].startswith("HP")], ["HP1", "HP2"])
        self.assertGreater(min(m["prior_clearance_mm"] for m in modules[1:]), 0.)
        self.assertGreater(min(m["bore_radius_mm"] for m in modules), 2.88)


if __name__ == "__main__":
    unittest.main()
