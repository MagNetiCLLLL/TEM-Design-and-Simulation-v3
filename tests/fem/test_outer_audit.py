"""Known circular-current integrals of a periodic field."""
import unittest

import numpy as np
from scipy.special import j1

from tools.nanoprobe_total_field.outer_audit import disk_integrator


class DiskTests(unittest.TestCase):
    def test_off_grid_center_and_signed_frequency(self):
        x = np.arange(-64, 64)/32.
        cx, cy = .0132, -.061
        theta = 2*np.pi*(3*x-4*x[:, None])/4.
        image = 1.+.6*np.sin(theta)
        fn, omitted = disk_integrator(x, image, (cx, cy))
        self.assertLess(omitted, 1.e-10)
        for r in (.011, .5, 1.77):
            kr = 2*np.pi*5*r/4.
            expected = np.pi*(r/4.)**2*(1.+.6*np.sin(2*np.pi*(3*cx-4*cy)/4.)*2*j1(kr)/kr)
            self.assertAlmostEqual(fn(r), expected, places=12)
        self.assertEqual(fn(0.), 0.)
        with self.assertRaises(ValueError):
            fn(2.)

    def test_rejects_nyquist_component_and_out_of_plane_data(self):
        x = np.arange(-32, 32)/32.
        signal = np.ones((64, 64))
        fn, _ = disk_integrator(x, signal, (0., 0.))
        self.assertAlmostEqual(fn(.5), np.pi/16.)
        signal[::2] = 0.
        with self.assertRaises(ValueError):
            disk_integrator(x, signal, (0., 0.))
        with self.assertRaises(ValueError):
            disk_integrator(x, np.ones((32, 32)), (0., 0.))
