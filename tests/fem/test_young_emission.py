"""Finite-temperature emission, absolute weights and matching to the solved gun."""

from unittest import TestCase

import numpy as np
from scipy.special import betainc, expit

from temsim.physics import cold_feg_sampling as cf
from temsim.physics.fei_tip_transport import field_at
from temsim.fem.profiles import default_fem_profile, gun_inputs, input_file, load_profile
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.gun_beam import kinetic_eV


class YoungEmission(TestCase):
    def test_impact_weights_are_applied_before_the_finite_strip_psf(self):
        from temsim.fem.eels_sensor import _spread, PSF_FWHM_PX

        x, y = np.array([.1, 9.75]), np.array([0., 1.2])
        w = np.array([5., 3.])
        params = 20, 3., PSF_FWHM_PX
        weighted = _spread(x, y, *params, weights=w)
        np.testing.assert_allclose(weighted, _spread(x.repeat([5, 3]), y.repeat([5, 3]), *params))
        self.assertLess(weighted.sum(), w.sum())
        with self.assertRaises(ValueError):
            _spread(x, y, *params, weights=-w)

    def test_sample_controls_and_reference_width(self):
        from tools.nanoprobe_total_field.eels_cold import control

        metrics, data = control(load_profile(default_fem_profile()), 131072, 48919)
        self.assertAlmostEqual(metrics["reference_field"]["fwhm_ev"], .2318, places=4)
        self.assertLess(metrics["legacy"]["quantiles"]["skew"], -.3)
        self.assertGreater(metrics["fresh_young"]["quantiles"]["skew"], .3)
        self.assertGreater(metrics["frozen_young"]["empty_fraction"], .4)
        self.assertLess(metrics["fresh_young"]["empty_fraction"], .02)
        for j, key in enumerate(("legacy", "frozen_young", "fresh_young"), start=1):
            self.assertEqual(data[:, j].sum() + metrics[key]["outside"], 32768)

    def test_energy_quantiles_and_moments(self):
        u = (np.arange(65536)+.5)/65536
        for field in (4.34, 8.61):
            d = cf.slope(field)
            eps = cf.total_ev(u, d)
            p = cf.KT/d
            np.testing.assert_allclose(betainc(p, 1-p, expit(eps/cf.KT)), u, atol=1.e-12)
            self.assertAlmostEqual(eps.mean(), -np.pi*cf.KT/np.tan(np.pi*p), delta=5e-6)
            self.assertAlmostEqual(eps.std(), np.pi*cf.KT/np.sin(np.pi*p), delta=4e-5)
            self.assertLess(eps.min(), -1.)
            self.assertGreater(eps.max(), .1)
        for field in (0., np.nan, .01, 14.):
            with self.assertRaises(ValueError):
                cf.slope(field)

    def test_direct_component_and_cancellation_proposals_integrate_the_same_law(self):
        # Simple cap with a known discrete radial measure.
        s = np.array([.002, .01, .034, .25])
        amps = np.array([1., 2., 3., 9.])
        table = s, np.sqrt(1.-s*s), np.full(len(s), 8.61), np.full(len(s), 17.), amps
        x, w, eps = cf._net(table, 131072, 4880)
        self.assertTrue(np.all(w > 0))
        self.assertAlmostEqual(w.sum(), 15., places=11)
        n = (x[:, :3]*1e9 + [0., 0., cf.R_NM])/(cf.R_NM+cf.MATCH_NM)
        normal = np.sum(n*x[:, 3:], axis=1)
        self.assertTrue(np.all(normal > 0))
        tangent_e = np.sum((x[:, 3:]-normal[:, None]*n)**2, axis=1)*cf.REST_EV/2
        np.testing.assert_allclose(kinetic_eV(x[:, 3:])-17, eps, atol=2e-12)
        site = np.argmin(abs(np.linalg.norm(n[:, :2], axis=1)[:, None]-s), axis=1)
        np.testing.assert_allclose(np.bincount(site, weights=w), amps, atol=.01)
        self.assertAlmostEqual(w@tangent_e/w.sum(), cf.slope(8.61), delta=.002)
        self.assertAlmostEqual(w@(eps*tangent_e)/w.sum(), (w@eps)*(w@tangent_e)/w.sum()**2, delta=.003)
        self.assertEqual(len(np.unique(eps)), len(x)//2)

    def test_installed_matching_uses_actual_potential(self):
        profile = load_profile(default_fem_profile())
        with np.load(input_file(profile, "electric_fem")) as field:
            ef, _, _ = gun_inputs(load_profile(input_file(profile, "source_profile")), field,
                                  load_bore_table(profile, "gun"))
        x, w, pairs, eps = cf.replay(profile, 8192, 48919)
        np.testing.assert_array_equal(pairs, np.arange(len(x))//2)
        np.testing.assert_array_equal(x[1::2], x[::2]*[-1, -1, 1, -1, -1, 1])
        np.testing.assert_array_equal(w[1::2], w[::2])
        self.assertAlmostEqual(w.sum(), profile["source_current_uA"])
        v = np.array([field_at(*a, ef)[0] for a in x[:, :3]])
        np.testing.assert_allclose(kinetic_eV(x[:, 3:])-v, eps, rtol=0., atol=1.e-10)
        self.assertGreater(x[:, 2].max(), 0)
        self.assertLess(x[:, 2].min(), 0)

    def test_gun_phase_and_work_at_the_exit(self):
        from temsim.physics.fei_tip_transport import transport
        from temsim.fem.gun_beam import GunTrace

        profile = load_profile(default_fem_profile())
        with np.load(input_file(profile, "electric_fem")) as field:
            ef, bf, stops = gun_inputs(load_profile(input_file(profile, "source_profile")), field,
                                       load_bore_table(profile, "gun"))
        x, _, _, eps = cf.replay(profile, 64, 48919)
        event, end, _ = transport(x, ef, bf, stops, np.empty(0), 0, .5, gun_exit_m=.45)
        ids = np.flatnonzero(event == -1)
        self.assertGreater(len(ids), 8)
        np.testing.assert_allclose(kinetic_eV(end[ids, 3:6])-cf.gun_gain_ev(), eps[ids], atol=1e-5, rtol=0.)
        g = GunTrace(x, ef, bf, stops, .45, .5, event)
        paths = g.paths(ids, end[ids], np.arange(8), np.full(len(ids), 3))
        self.assertTrue(np.all(np.isfinite(paths["gun_xy_mm"][:8])))
        self.assertEqual(paths["gun_z_mm"][0], 0.)
        self.assertEqual(paths["gun_z_mm"][-1], 450.)
