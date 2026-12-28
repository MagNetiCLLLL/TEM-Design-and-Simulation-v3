"""Intermediate image clearance and signed magnification on the B relay."""
import unittest

import numpy as np

from temsim.fem import normal_default, projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile
from tools.nanoprobe_total_field import projector_image_fit as fit


class ImagePlaneFitTests(unittest.TestCase):
    def test_angular_hermite_reproduces_cubic_both_directions(self):
        z = np.array([0., .2, .5, 1., 1.3, 2., 2.6])
        b = z**3-2*z+1
        d = 3*z*z-2
        path = np.stack([z, b, z, d], axis=-1)
        for target, start in ((.48, 1), (1.4, 3), (1.7, 3)):
            value = fit._angular_block(z, target, path[start:], start)
            self.assertAlmostEqual(value, target**3-2*target+1, places=13)

    def test_clearance_rejects_empty_intervals_and_near_peak_images(self):
        peaks = dict(OL=0., DL=100., IL=200., P1=300., P2=400.)
        images = [dict(z_mm=z) for z in (60., 191.95, 250., 380.)]
        np.testing.assert_allclose(fit.check_spacing(peaks, images, 8.05), [40., 8.05, 50., 20.])
        for invalid in (images[:-1], [*images[:2], images[1], images[3]],
                        [*images[:3], dict(z_mm=394.)]):
            with self.assertRaises(ValueError):
                fit.check_spacing(peaks, invalid, 8.05)

    def test_installed_relay_keeps_objective_and_matches_all_targets(self):
        profile = load_profile(default_fem_profile())
        plan = normal_default.dual_gap_drives(profile)
        ol = plan["objective_lens/physical-pack-4"]
        geometry = pj.projector_geometry(profile, "camera")
        field = pj.projector_field(profile, geometry.detector_z_mm)
        nodes = fit.ca._nodes(field, geometry, 300000.)
        peaks = field.meta["peak_z_mm"]
        for gap in (6.05, 8.05, 10.05, 12.05):
            with self.subTest(gap=gap):
                amps = fit.fit(nodes, ol, peaks, gap)
                self.assertEqual(amps[0], ol)
                sol = fit.ca.validate_setting(field, geometry, "imaging", 100000., 300000., amps, nodes)
                self.assertAlmostEqual(sol.a[-1]/100000., -1., places=8)
                images = sol.intermediate_planes()["images"]
                margins = fit.check_spacing(peaks, images, gap)
                self.assertAlmostEqual(margins[1], gap, places=5)
                self.assertAlmostEqual(margins[3], gap, places=5)
