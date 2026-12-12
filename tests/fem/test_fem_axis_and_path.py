"""Regression checks for the near-axis derivative and the corrected relay."""

import unittest

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.resources import capacity
from temsim.fem.profiles import default_fem_profile, input_file, load_profile, validate_active_fem_profile
from temsim.optics.relative_crossovers import relative_rules
from temsim.physics.joint_fem_column import POLAR_INTERPOLATION, RoundFlux, axis_slopes, polar_field


class FluxTests(unittest.TestCase):
    def test_radial_field_uses_derivative_of_the_same_axial_flux(self):
        z = np.linspace(-.5, .5, 9)
        r = np.linspace(0., .1, 6)
        a = np.arange(16) * np.pi / 8
        zz, rr, aa = np.meshgrid(z, r, a, indexing="ij")
        # Smooth Bz plus a non-axisymmetric term. The exported radial
        # component deliberately uses the wrong derivative.
        samples = np.stack((rr*np.cos(aa) + rr**2*np.cos(2*aa),
                            rr*np.sin(aa) - rr**2*np.sin(2*aa),
                            zz**3 + zz*rr**2 + rr**3*np.cos(3*aa)), axis=-1)
        flux = RoundFlux(z, r, samples)
        spline = CubicSpline(z, samples)
        nodes = np.linspace(-.5, .5, 25)
        field = flux.apply(nodes, spline(nodes))
        x, y, phi = np.meshgrid(nodes, r, a, indexing="ij")
        radial = -(1.5*x**2*y + .25*y**3)
        np.testing.assert_allclose(field[..., 0], radial*np.cos(phi) + y**2*np.cos(2*phi), atol=1e-14)
        np.testing.assert_allclose(field[..., 1], radial*np.sin(phi) - y**2*np.sin(2*phi), atol=1e-14)
        np.testing.assert_array_equal(field[..., 2], spline(nodes)[..., 2])
        np.testing.assert_array_equal(field[:, 0, :, :2], 0.)
        for subset in np.array_split(np.arange(len(nodes)), 3):
            block = flux.apply(nodes[subset], spline(nodes[subset]))
            np.testing.assert_allclose(block, field[subset], atol=1e-15)
        with self.assertRaisesRegex(ValueError, "left the tabulated field"):
            flux.apply([1.], spline([1.]))

    def test_linear_superposition_and_zero_net_impulse_through_fringe(self):
        z = np.linspace(0., 1., 17)
        r = np.arange(5) * .001
        a = np.zeros((len(z), len(r), 8, 3))
        b = a.copy()
        a[5:9, :, :, 2] = 1.
        b[7:13, :, :, 2] = -.4
        nodes = np.linspace(0., 1., 33)

        def interpolate(samples):
            return RoundFlux(z, r, samples).apply(nodes, CubicSpline(z, samples)(nodes))

        combined = interpolate(a + 2*b)
        np.testing.assert_allclose(combined, interpolate(a) + 2*interpolate(b), atol=1e-14)
        # Simpson integrates the spline derivative exactly on every knot interval.
        from scipy.integrate import simpson
        impulse = simpson(combined[:, :, 0, 0], x=nodes, axis=0)
        np.testing.assert_allclose(impulse, 0., atol=1e-16)


class PolarAxisTests(unittest.TestCase):
    def setUp(self):
        self.radii = np.arange(5.) * .25
        self.azimuth = 2 * np.pi * np.arange(32) / 32
        # x,y are in radial cells. Linear + cubic, then a hexapole
        # component with a quartic correction, then a uniform field.
        x = np.arange(5.)[:, None] * np.cos(self.azimuth)
        y = np.arange(5.)[:, None] * np.sin(self.azimuth)
        r2 = x*x + y*y
        self.field = np.stack(((2*x - 3*y)*(1 + .2*r2),
                               (x*x - y*y)*(1 + .1*r2), np.ones_like(x)), axis=-1)[None]
        self.slopes = axis_slopes(self.field)

    def at(self, cells, angle):
        r = cells * self.radii[1]
        return np.asarray(polar_field(r*np.cos(angle), r*np.sin(angle), r, 0,
                                      self.field, self.radii, self.slopes))

    def test_only_linear_cartesian_terms_contribute_at_the_axis(self):
        np.testing.assert_allclose(self.slopes[0], [[2., 0., 0.], [-3., 0., 0.]], atol=1e-12)
        for a in (.117, 1.249, 2.71, 5.38):
            derivative = (self.at(1e-7, a) - self.at(0., a)) / (1e-7 * self.radii[1])
            np.testing.assert_allclose(derivative, [(2*np.cos(a)-3*np.sin(a))/.25, 0., 0.],
                                       atol=2e-6)
            self.assertLess(abs(self.at(1e-5, a)[1]), 2e-10)

    def test_first_measured_ring_is_unchanged_and_slope_is_continuous(self):
        for j, a in enumerate(self.azimuth):
            np.testing.assert_allclose(self.at(1., a), self.field[0, 1, j], atol=1e-13)
        h = 1e-6
        a = .107
        np.testing.assert_allclose((self.at(1+h, a)-self.at(1., a))/h,
                                   (self.at(1., a)-self.at(1-h, a))/h, atol=1e-5)


class RelayTests(unittest.TestCase):
    def test_normal_and_large_keep_distinct_condenser_intervals(self):
        normal = {key: n for key, _, _, n in relative_rules(False)}
        large = {key: n for key, _, _, n in relative_rules(True)}
        self.assertEqual(normal["c2_to_c3"], 0)
        self.assertEqual(normal["c3_to_adl"], 1)
        self.assertEqual(large, dict(normal, c2_to_c3=1))

    def test_normal_result_includes_virtual_dp12_and_the_measured_offsets(self):
        profile = load_profile(default_fem_profile())
        validate_active_fem_profile(profile)
        for key in profile["assets"]:
            with self.subTest(asset=key):
                input_file(profile, key)
        result = load_profile(input_file(profile, "result"))
        self.assertEqual(result["column_interpolation"], POLAR_INTERPOLATION)
        metrics = result["geometric_probe"]
        self.assertEqual(metrics["sample"], result["sample"])
        self.assertLessEqual(metrics["effective_rays"], metrics["sample"])
        report = result["relative_crossovers"]
        intervals = report["intervals"]
        for name, ref in report["relay_diagnostics"]["positions"].items():
            row = intervals[name]
            start, stop = row["bounds_mm"]
            self.assertLess(start, ref["reference_mm"])
            self.assertLess(ref["reference_mm"], stop)
            np.testing.assert_allclose(ref["waist_offset_mm"],
                                       np.array(row["waist_z_mm"])-ref["reference_mm"])
        self.assertEqual(intervals["downstream_output"]["between"], ["tl12_plane", "mini_entrance"])


class ResourceTests(unittest.TestCase):
    def test_capacity_honours_lower_limits_and_other_host_work(self):
        self.assertEqual(capacity(32, 0., 1000, 1000, 32), (16, 500))
        self.assertEqual(capacity(32, 20., 1000, 800, 3), (3, 500))
        self.assertEqual(capacity(32, 60., 1000, 400, 16), (4, 150))
        for busy, available in ((75., 900), (10., 250)):
            with self.assertRaises(RuntimeError):
                capacity(32, busy, 1000, available, 6)
