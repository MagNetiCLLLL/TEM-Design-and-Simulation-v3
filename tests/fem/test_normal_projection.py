"""Scope and error coordinates of the installed Normal B projector."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.projector import normal_projection_drives
from temsim.fem.projector_calibration import refine_branch
from tools.nanoprobe_total_field.normal_projection_audit import angular_error
from tools.nanoprobe_total_field.projector_diffraction_fit import residual, TILT


class NormalProjectorTests(unittest.TestCase):
    @staticmethod
    def select(mode="imaging", detector="camera", target=None, ol=-11.961822103187144,
               energy=300000, geometry="split_return"):
        return normal_projection_drives({}, {"illumination": {"geometry": geometry}},
                                        mode, detector, target, ol, energy)

    @patch("temsim.fem.normal_default.matches_relay", return_value=True)
    def test_receiver_specific_defaults_and_opt_out(self, _):
        im = self.select()
        camera = self.select("diffraction")
        screen = self.select("diffraction", "flu_screen", 50.)
        for setting in (im, camera, screen):
            self.assertEqual(set(setting), {"DL", "IL", "P1", "P2"})
        self.assertEqual(im, self.select(target=1.e5))
        self.assertTrue(all(v > 0 for v in im.values()))
        self.assertNotEqual(camera, screen)
        for setting in (camera, screen):
            self.assertLess(setting["DL"], 0.)
            self.assertLess(setting["P2"], 0.)
        for kwargs in (dict(detector="haadf", mode="diffraction"), dict(geometry="tecnai"),
                       dict(detector="flu_screen"), dict(mode="diffraction", target=500.),
                       dict(target=400000.), dict(ol=-12.), dict(energy=200000)):
            self.assertIsNone(self.select(**kwargs))

    @patch("temsim.fem.normal_default.matches_relay", return_value=False)
    def test_other_illumination_keeps_generic_fit(self, _):
        self.assertIsNone(self.select())

    @patch("temsim.fem.normal_default.check_dual_gap")
    def test_nanoprobe_pair_changes_four_drives_only(self, check):
        from temsim.fem.projector import _normal_settings
        from temsim.fem.projector_zoom import PROJECTORS

        report = {"illumination": {"mode": "nano_probe", "geometry": "split_return"}}
        for surface, mag in (("flu_screen", 50000), ("camera", 100000)):
            def select_entry(mode, target):
                return _normal_settings({}, report, mode, surface, target, -11.961822103187144, 300000.)[1]
            image = select_entry("imaging", mag)
            diff = select_entry("diffraction", 50.)
            self.assertTrue(diff["fixed_image_insert"])
            self.assertEqual(set(diff["drives_A"]), set(PROJECTORS))
            for key in PROJECTORS:
                self.assertNotEqual(image["drives_A"][key], diff["drives_A"][key])
            for key in ("detector", "insert_A", "cartridge_A", "trim_rad", "dp_rad", "hp2_rad",
                        "camera_adapter", "wide_exit", "multipoles_enabled", "reference_energy_eV"):
                self.assertEqual(image[key], diff[key], key)
            self.assertEqual(select_entry("imaging", mag), image)
        self.assertEqual(check.call_count, 6)

    def test_invalid_drives(self):
        for drives in (dict(OL=1, IL=1, P1=2, P2=1), dict(DL=1, IL=np.nan, P1=1, P2=1)):
            with self.assertRaisesRegex(ValueError, "four finite"):
                refine_branch(None, "imaging", 1.e5, -12., drives)

    def test_rotated_signed_object_and_detector_errors(self):
        cal = dict(mode="imaging", a=-1.e5, rotation_rad=np.pi/2)
        hit = np.array([[0., -.1]])
        np.testing.assert_allclose(angular_error(cal, .03, hit), [1.], atol=1.e-12)
        cal.update(mode="diffraction", target=50., b_mm=-50.)
        hit = np.array([[.002, -1.5]])
        np.testing.assert_allclose(angular_error(cal, .03, hit), [2j], atol=1.e-12)
        np.testing.assert_allclose(residual(0., -50., np.pi/2, [0., -50.*TILT]),
                                   np.zeros(4), atol=1.e-12)
