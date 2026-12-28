"""Check the independent leakage solve against an air-core solenoid."""
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import trapezoid

from tools.nanoprobe_total_field import image_round_leakage as leakage


class LeakageTests(unittest.TestCase):
    def test_air_core_sign_strength_and_far_field(self):
        iron, packs, sample = leakage.layout(False)
        for part in iron.values():
            part["mu_r"] = 1.
        with patch.object(leakage, "layout", return_value=(iron, packs, sample)):
            result = leakage.evaluate(2.8, 500., 1.5, False)
        # Integrate the exact axial field of cylindrical current sheets over
        # the winding thickness. Compare both the bore and the remote sample.
        winding = packs[0]
        a, b = winding["inner"], winding["outer"]
        h = winding["stop"]-winding["start"]
        r = np.linspace(a, b, 501)

        def field(z):
            u, v = z-winding["start"], z-winding["stop"]
            flux = trapezoid(u/np.hypot(r, u)-v/np.hypot(r, v), r)
            return flux*leakage.MU0*1000*winding["turns"]/(2*h*(b-a))

        mid = (winding["start"]+winding["stop"])/2
        np.testing.assert_allclose(result["direct_centre_Bz_T_per_A"][0], field(mid), rtol=.015)
        np.testing.assert_allclose(result["specimen_Bz_T_per_A"][0], field(sample), rtol=.04)
        self.assertLess(max(result["relative_residual"]), 1.e-9)
