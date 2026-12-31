"""The phosphor diagnostic must distinguish projection errors from the true probe."""
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from tools.nanoprobe_total_field.screen_probe_check import cubic_bias, pupil, spot


class ScreenProbeChecks(TestCase):
    def test_signed_rotation_defocus_and_cubic_are_separated(self):
        class SyntheticTransfer:
            def trace(self, rays, energy, *, canonical, keep):
                s = rays[:, 2:]
                r2 = np.sum(s**2, axis=1, keepdims=True)
                # Cubic plus an opposing fifth-order contribution.
                object_mm = rays[:, :2] + s * (2.e-6 + r2 * (-.002 + r2*2.2))
                image_mm = object_mm @ np.array([[0., 50000.], [-50000., 0.]])
                return SimpleNamespace(hit=np.ones(len(rays), bool), final_mm=image_mm)

        _, profile = pupil(SyntheticTransfer(), 300000.)
        self.assertAlmostEqual(profile["b_norm_mm"], .1, places=10)
        self.assertAlmostEqual(profile["signed_radial_cubic_mm"], -.002, places=10)
        edge = profile["measured_30_mrad_nm"]
        self.assertLess(edge["nonlinear_rms"], edge["after_ideal_cubic_subtraction_rms"])

    def test_virtual_cubic_offset_improves_display_but_broadens_object(self):
        slopes = np.array([[.03, 0], [0, .01], [0, -.01], [-.03, 0]])
        sin = slopes / np.sqrt(1. + np.sum(slopes**2, axis=1, keepdims=True)) / np.sin(.03)
        mapped = .12 * sin * np.sum(sin**2, axis=1, keepdims=True)
        weights = np.array([1., 3., 2., 1.])
        result = cubic_bias(np.zeros_like(mapped), mapped, slopes, weights)
        self.assertAlmostEqual(result["bias_nm_at_30mrad"], -.12)
        self.assertEqual(result["object_rms_at_object_optimum_nm"], 0.)
        self.assertGreater(result["object_rms_at_apparent_optimum_nm"], 0.)
        self.assertAlmostEqual(result["object_rms_at_apparent_optimum_nm"], spot(mapped, weights)["rms_radius"])
