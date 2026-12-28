"""Check the C50 gradient and focus reference independently of the installed column."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import normal_focus_fit as fit, normal_wave, focus_validation
from tools.nanoprobe_total_field.geometric_fit import GeometricResidual


class FocusFitTests(unittest.TestCase):
    def test_signed_polar_gradient_with_moving_angles(self):
        r = np.sqrt(np.linspace(.02, 1., 12))
        z = (r[:, None]*np.exp(2j*np.pi*np.arange(32)/32.)).ravel().repeat(2)
        uv = np.column_stack((z.real, z.imag))
        d = np.tile([-.4, .4], len(z)//2)
        energy, w = 300000.+d, np.ones(len(z))/len(z)
        inc = np.column_stack([uv*0., uv*.0003])
        model = SimpleNamespace(weights=w, trace=SimpleNamespace(energy=energy),
                                merit=GeometricResidual(inc, energy, w))
        xy = z*(-.24*abs(z)**4+.31*abs(z)**6+.12*d)
        q = .030*z
        v = q/np.sqrt(1.-abs(q)**2)
        endpoint = np.column_stack([xy.real*1.e-9, xy.imag*1.e-9, v.real, v.imag])
        jac = np.zeros((len(z), 4, 2))
        jac[:, :2, 0] = uv*abs(z[:, None])**4
        jac[:, 2:, 1] = uv*30./(1.-abs(q[:, None])**2)**1.5
        # Scaling the direction cosines by 1+t scales the fitted value by (1+t)^-5.
        response = fit.c50(model, endpoint, jac, 0.)
        np.testing.assert_allclose(response, [-.24, 1., 1.2], atol=1.e-7)
        pole = normal_wave.geometry(dict(current_uA=w, entrance=inc, energy_eV=energy,
                                         end=endpoint, axial_field_T=0.))["polar"]["fits"]["9"]
        self.assertAlmostEqual(response[0], pole["terms"]["C50"]["value_nm"]*.030**5, places=10)

    def test_common_series_drive_moves_the_focus_and_preserves_other_currents(self):
        a = np.arange(15, dtype=float)
        initial = a.copy()

        def trace(x, ids):
            focus = .5+(x[fit.OL]-initial[fit.OL])*2.5e5
            y = np.zeros((4, 4))
            y[:, 2:] = [[.03, 0.], [-.03, 0.], [0., .02], [0., -.02]]
            y[:, :2] = 1.e-8-y[:, 2:]*focus*1.e-9
            return y[ids]

        model = SimpleNamespace(trace=trace, current=np.array([1., 2., 1., 2.]), index=np.arange(4))
        moved, log = fit.calibrate(model, a)
        np.testing.assert_array_equal(a, initial)
        self.assertEqual(np.flatnonzero(moved-a).tolist(), [fit.OL])
        self.assertAlmostEqual(log["delta_A"], .00016, places=11)
        self.assertAlmostEqual(log["achieved_nm"], 40., places=7)
        self.assertAlmostEqual(log["original_nm"], .5, places=8)

    def test_focus_refinement_uses_local_field(self):
        x = np.array([[-1.e-9, 0., .02, 0.], [1.e-9, 0., -.02, 0.]])
        rays = dict(current_uA=np.ones(2), end=x)

        def propagate(state, raw, z):
            y = x.copy()
            y[:, 0] += x[:, 2]*(z+.0001*z**2)*1.e-9
            y[:, 2] *= 1.+.0002*z
            return dict(raw, end=y)

        with patch.object(focus_validation.planes, "propagate", side_effect=propagate) as p:
            focus, beam = focus_validation.center(None, rays)
        self.assertGreater(p.call_count, 1)
        self.assertAlmostEqual(focus+.0001*focus**2, 50., places=6)
        self.assertLess(abs(beam["end"][:, 0]).max(), 1.e-17)
