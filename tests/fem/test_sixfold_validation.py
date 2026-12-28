"""Check the continuous outer-peak measurement against a band-limited image."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from tools.nanoprobe_total_field.sixfold_validation import refine_peak
from tools.nanoprobe_total_field.sixfold_polar import integrate


class OuterPeakTests(unittest.TestCase):
    def test_polar_integral_of_known_sixfold_pattern(self):
        x = (np.arange(160)-80)*.01
        cx, cy = .023, -.047
        z = x-cx+1j*(x[:, None]-cy)
        power = np.exp(-.5*(abs(z)/.09)**2)*(abs(z)**6+.5*(z**6).real)
        result = integrate(x, power, (cx, cy), angles=192)
        self.assertAlmostEqual(result["sixth_fraction"], .25, places=7)
        self.assertAlmostEqual(result["third_fraction"], 0., places=7)

    def test_refine_away_from_pixel_centers(self):
        n, pitch = 256, .016
        x = (np.arange(n)-n//2)*pitch
        cx, cy = .021, -.035
        x0, y0 = 1.214, .291
        def bump(center):
            return (.5+.5*np.cos(2.*np.pi*(x-center)/(n*pitch)))**72
        density = 3.4*bump(x0)*bump(y0)[:, None]+9.*bump(cx)*bump(cy)[:, None]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            np.savez(path/"wave.npz", x_nm=x, centroid_xy_nm=[cx, cy], intensity_uA=density*pitch**2*1.e-6)
            peak = refine_peak(path)
            self.assertLess(peak["pixel_pA_nm2"], 3.4)
            self.assertAlmostEqual(peak["interpolated_pA_nm2"], 3.4, places=9)
            self.assertAlmostEqual(peak["radius_nm"], np.hypot(x0-cx, y0-cy), places=6)
            with self.assertRaises(ValueError):
                refine_peak(path, threshold=4.)
