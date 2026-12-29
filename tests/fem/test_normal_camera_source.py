"""Independent beam ledger checks for the translated TEM exposure."""
import unittest

import numpy as np

from temsim.fem.tem_scan import BINS
from temsim.physics.fei_tip_transport import REST_EV
from tools.nanoprobe_total_field.normal_camera_source import energy_summary, verify_orbits


class CameraSourceTests(unittest.TestCase):
    def setUp(self):
        self.gun = dict(weights=np.array([4., 4., 5., 5., 9., 9.]),
                        parents=np.array([2, 2, 7, 7, 1, 1]),
                        events=np.array([-1, -1, 2, 2, -1, -1]),
                        survivors=np.zeros((4, 10)), offset=12, turns=2, scrambles=2)
        self.gun["survivors"][:, 5] = [1., 1., 2., 2.]
        nominal = REST_EV*4./(1.+np.sqrt(5.))
        self.rays = dict(ray_ids=np.array([16, 17, 22, 23]), energy_eV=np.full(4, nominal),
                         current_uA=np.full(4, 2.25), parent_ids=np.array([1, 1, 1, 1]),
                         entrance=np.array([[1., 0., .5, 0.], [-1., 0., -.5, 0.],
                                            [0., 1., 0., .5], [0., -1., 0., -.5]]),
                         end=np.zeros((4, 4)))

    def test_signed_rotations_and_two_scrambles(self):
        info = verify_orbits(self.rays, **self.gun)
        self.assertEqual(info["contribution_pA"], 9.e6)
        self.assertEqual(info["verified_specimen_ids"], 4)
        self.assertEqual(info["confirmed_base_arrivals"], 2)

    def test_rejects_repeated_ids_weights_and_corrupt_energies(self):
        for key in ("ray_ids", "current_uA", "parent_ids", "energy_eV", "entrance"):
            with self.subTest(key=key):
                changed = self.rays[key].copy()
                changed[-1] += 1
                with self.assertRaises(ValueError):
                    verify_orbits(dict(self.rays, **{key: changed}), **self.gun)
        # A source intercepted at the gun cannot reappear at the specimen.
        self.rays["ray_ids"] -= 2
        with self.assertRaisesRegex(ValueError, "surviving source"):
            verify_orbits(self.rays, **self.gun)

    def test_moments_and_flux_of_current_quantiles(self):
        energy = 300000. + np.linspace(0., 3., BINS*15)
        weights = np.linspace(1.e-9, 4.e-9, len(energy))
        report = energy_summary(energy, weights)
        self.assertEqual(len(report["centre_eV"]), BINS)
        self.assertEqual(sum(report["rays"]), len(energy))
        self.assertAlmostEqual(sum(report["current_pA"]), weights.sum()*1.e6)
        self.assertAlmostEqual(np.average(report["centre_eV"], weights=report["current_pA"]),
                               np.average(energy, weights=weights), places=8)
        self.assertLess(report["retained_variance"], 1.)
        with self.assertRaisesRegex(ValueError, "128 populated"):
            energy_summary(energy*0.+300000., weights)
