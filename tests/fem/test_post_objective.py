"""Downstream objective shaping at the unchanged Normal B handoff."""
import unittest

import numpy as np
from scipy.special import i0

from temsim.fem import post_objective as trim
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import projector_field, projector_geometry
from temsim.fem.projector_calibration import _nodes, _path
from tools.nanoprobe_total_field import post_objective_fit as fit


class ObjectiveTrimTests(unittest.TestCase):
    def test_harmonic_and_support_constraints(self):
        z = np.array([-1., 0., .5*trim.LENGTH_MM, trim.LENGTH_MM, trim.LENGTH_MM+1.])
        k = np.arange(len(trim.COEFFICIENTS_T))*np.pi/trim.LENGTH_MM
        x = np.array(trim.COEFFICIENTS_T)
        basis = fit.expansion()
        modes = trim.modes(z, [0., .15, 1., trim.RADIUS_MM])
        np.testing.assert_array_equal(modes[[0, 1, 3, 4]], 0.)
        np.testing.assert_allclose(modes[2, 0], np.cos(k*z[2]), atol=2.e-15)
        np.testing.assert_allclose(modes[2, -1], modes[2, 0]*i0(k*trim.RADIUS_MM))
        self.assertAlmostEqual(np.linalg.norm(x*i0(k*trim.RADIUS_MM)), fit.WALL_NORM_T, places=7)
        for end in (0., trim.LENGTH_MM):
            for order in (0, 2):
                row = np.cos(k*end)*k**order
                np.testing.assert_allclose(row @ basis, 0., atol=1.e-14)
                self.assertAlmostEqual(row @ x, 0., places=12)

    def test_flux_curl_has_zero_divergence_in_the_fringe(self):
        # Finite differences of r*Br and Bz, including both axial tapers.
        z = np.array([.7, 1.2, 3., 9., 10.])
        r = np.array([.01, .2, 1.5, 2.86])
        h = 1.e-5
        axial = (fit.trim_components(z+h, r)[0]-fit.trim_components(z-h, r)[0])/(2.*h)
        radial = ((r+h)*fit.trim_components(z, r+h)[1]-(r-h)*fit.trim_components(z, r-h)[1])/(2.*h*r)
        np.testing.assert_allclose(axial+radial, 0., atol=1.e-7)

    def test_trim_isolated_in_space_and_preserves_angular_column(self):
        profile = load_profile(default_fem_profile())
        geometry = projector_geometry(profile)
        field = projector_field(profile, geometry.detector_z_mm)
        before = field.bz_t_per_a.copy()
        with self.assertRaises(ValueError):
            trim.apply_trim(field, trim.CURRENT_A-.001)
        shaped = trim.apply_trim(field, trim.CURRENT_A)
        with self.assertRaises(ValueError):
            trim.apply_trim(shaped, trim.CURRENT_A)
        np.testing.assert_array_equal(before, field.bz_t_per_a)
        np.testing.assert_array_equal(shaped.bz_t_per_a_r[0], field.bz_t_per_a_r[0])
        np.testing.assert_array_equal(shaped.bz_t_per_a_r[:, :, 1:], field.bz_t_per_a_r[:, :, 1:])
        end = field.meta["windows_mm"]["OL"][1]
        outside = field.z_mm >= end
        np.testing.assert_array_equal(shaped.bz_t_per_a_r[outside], field.bz_t_per_a_r[outside])
        np.testing.assert_array_equal(shaped.bz_t_per_a_r[:, 0], shaped.bz_t_per_a)
        self.assertNotIn("post_objective", field.meta)
        self.assertNotEqual(field.meta["basis_sha256"], shaped.meta["basis_sha256"])
        self.assertGreater(shaped.meta["post_objective"]["peak_axis_trim_T"], .04)
        current = np.array([trim.CURRENT_A, 0., 0., 0., 0.])
        columns = []
        for source in (field, shaped):
            nodes = _nodes(source, geometry, fit.ENERGY_EV)
            pos = np.searchsorted(nodes[0], end+2.)
            columns.append(_path(nodes, current)[0][pos, [1, 3]])
        np.testing.assert_allclose(*columns, rtol=0., atol=1.e-10)
