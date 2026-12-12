"""Analytical reference cases for the m=3 vacuum continuation."""
import unittest

import numpy as np
from scipy.special import iv, ivp

from temsim.physics.hexapole_stencil import hexapole_stencil


class HexapoleDiscretizationTests(unittest.TestCase):
    def test_constant_wall_exposes_the_discrete_cubic_and_cartesian_leakage(self):
        case = hexapole_stencil()
        r = case["r_mm"]
        h, wall = r[0], r[-1]
        self.assertAlmostEqual(h, .144000005)
        self.assertAlmostEqual(wall, 2.736000095)
        # Central differentiation is used at the interior rings. The last
        # ring has a different one-sided derivative and is excluded here.
        denom = wall**3 + h*h*wall/8
        expected = (3*r[:-1, None]**2 + h*h*np.array([9/8, 3/8]))/denom
        np.testing.assert_allclose(case["raw"][:-1], expected, rtol=1e-12)
        radial, tangent = case["raw"][:3].T
        # Bx+i By = exp(i theta)(Br+i Btheta). The +4 to -2 amplitude
        # ratio is the difference over the sum of the two amplitudes.
        np.testing.assert_allclose((radial-tangent)/(radial+tangent), [1/10, 1/34, 1/74])
        np.testing.assert_allclose(case["regular"], case["analytic"], rtol=1e-12)

    def test_modulated_wall_preserves_the_dirichlet_trace_and_uses_bessel_derivatives(self):
        for wavelength in (5., 10., 20.):
            with self.subTest(wavelength=wavelength):
                case = hexapole_stencil(wavelength_mm=wavelength)
                r = case["r_mm"]
                k = 2*np.pi/wavelength
                expected = np.column_stack((k*ivp(3, k*r), 3*iv(3, k*r)/r))/iv(3, k*r[-1])
                np.testing.assert_allclose(case["analytic"], expected, rtol=1e-12)
                self.assertAlmostEqual(case["regular"][-1, 1], 3/r[-1])
                raw = abs(case["raw"][:3]/expected[:3]-1)
                regular = abs(case["regular"][:3]/expected[:3]-1)
                self.assertTrue(np.all(regular < raw))

    def test_two_pitch_refinement_at_the_same_physical_radii(self):
        for wavelength in (2., 5., 10., 20.):
            with self.subTest(wavelength=wavelength):
                errors = []
                for factor in (1, 2, 4):
                    case = hexapole_stencil(intervals=19*factor, axial_pitch_mm=.25/factor,
                                           wavelength_mm=wavelength)
                    indices = np.arange(1, 4)*factor - 1
                    np.testing.assert_allclose(case["r_mm"][indices], np.arange(1, 4)*.144000005)
                    errors.append(abs(case["regular"][indices]/case["analytic"][indices]-1))
                # Both pitches are halved each time. Expect roughly fourfold improvement.
                ratios = np.array(errors[:-1])/np.array(errors[1:])
                self.assertTrue(np.all((ratios > 3.) & (ratios < 5.)), ratios)

    def test_axial_dispersion_remains_at_fixed_axial_pitch(self):
        case = hexapole_stencil(intervals=19*8, wavelength_mm=2.)
        fixed = 7
        radial_error = abs(case["regular"][fixed]/case["axial_discrete"][fixed]-1)
        total_error = abs(case["regular"][fixed]/case["analytic"][fixed]-1)
        self.assertTrue(np.all(radial_error < .003))
        self.assertTrue(np.all(total_error > .1))

    def test_rejects_unresolved_wavelength_and_invalid_grids(self):
        for args in ({"wavelength_mm": .5}, {"wavelength_mm": np.nan}, {"wall_mm": 0.},
                     {"intervals": 3}, {"intervals": 4.5}, {"axial_pitch_mm": 0.}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                hexapole_stencil(**args)
