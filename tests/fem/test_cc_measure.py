"""Fixed gun-exit chromatic focal response on analytic paraxial pencils."""
from __future__ import annotations

import unittest

import numpy as np

from tools.nanoprobe_total_field.cc_measure import (
    ENERGY_EV, RADII_UM, _aperture, _focus_m, _paraxial, _pencil,
)


class FixedExitTests(unittest.TestCase):
    def test_effective_object_and_joint_shrinking_of_positions_and_slopes(self):
        lever = .379
        pencil = _pencil(lever)
        np.testing.assert_allclose(pencil[..., :2], lever*pencil[..., 2:], atol=1.e-19)
        np.testing.assert_allclose(pencil.mean(axis=1), 0., atol=1.e-19)
        radii = np.linalg.norm(pencil[..., :2], axis=-1)
        np.testing.assert_allclose(radii*1.e6, np.repeat(RADII_UM[:, None], 8, axis=1))
        with self.assertRaisesRegex(ValueError, "upstream"):
            _pencil(0.)

    def test_signed_cc_with_common_transverse_drift_and_radius_error(self):
        delta = .25
        e = delta*np.arange(-2, 3)/2.
        v = _pencil(.37)[..., 2:]*500.
        radii = RADII_UM[None, :, None, None]
        direction = (1.-.3*e[:, None, None, None])*v
        for signed in (-1.6, 2.35):
            # Focus in metres with known quadratic pupil and cubic energy terms.
            de = e[:, None, None, None]
            z = 2.e-8+(signed+1.7*radii**2+.3*de**2)*1.e-3*de/ENERGY_EV
            xy = -z*direction+de*np.array([7.e-10, -3.e-10])
            beams = np.concatenate((xy, direction+de*1.e-4), axis=-1)
            result = _paraxial(beams, delta)
            self.assertAlmostEqual(result["cc_mm"], signed, places=10)
            self.assertAlmostEqual(result["paraxial_focus_offset_nm"], 20.)
            self.assertGreater(result["energy_step_change_mm"], 1.e-4)
            self.assertLess(result["radius_step_change_mm"], 1.e-10)
            self.assertEqual(len(result["pencils"]), 3)

    def test_aperture_includes_motion_of_centroid(self):
        delta = .125
        e = delta*np.arange(-2, 3)/2.
        rays = np.zeros((5, 4, 4))
        rays[:, :, 2:] = [[.01, 0.], [-.01, 0.], [0., .01], [0., -.01]]
        rays[:, :, :2] = e[:, None, None]*1.e-9*np.array([.3, .4])
        result = _aperture(rays, delta)
        self.assertAlmostEqual(result["rms_nm_per_eV"], .5)
        self.assertAlmostEqual(result["coarse_nm_per_eV"], .5)
        self.assertAlmostEqual(result["focus_response_mm"], 0.)
        self.assertAlmostEqual(result["step_change_rms_nm_per_eV"], 0.)

    def test_parallel_rays_have_no_focus(self):
        with self.assertRaisesRegex(ValueError, "angular support"):
            _focus_m(np.zeros((16, 4)))
