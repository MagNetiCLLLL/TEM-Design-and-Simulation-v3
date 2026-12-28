"""Checks for the archived Normal current search, Fourier merit and scan origin."""
import unittest

import numpy as np

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, load_profile
from tools.nanoprobe_total_field import normal_halo_fit as fit


class HaloFitTests(unittest.TestCase):
    def test_replay_matches_installed_hardware_and_series_objective(self):
        profile = load_profile(default_fem_profile())
        record = load_profile(fit.CHECKPOINT)
        relay = fit.recipe(profile, record)
        self.assertEqual(relay, load_profile(fit.CHECKPOINT.with_name("relay.json")))
        ol = [v for k, v in relay["current_A"].items() if k.startswith("objective_lens/")]
        self.assertEqual(len(ol), 2)
        self.assertEqual(ol[0], ol[1])
        for key in ("condenser_lens_1", "condenser_lens_2"):
            self.assertFalse(any(k.startswith(key+"/") for k in relay["current_A"]))
        with self.assertRaises(ValueError):
            fit.recipe(profile, record | dict(fraction=1.01))
        with self.assertRaises(ValueError):
            fit.recipe(profile, record | dict(controls=record["controls"][::-1]))

    def test_auto_registration_follows_drives_and_aperture(self):
        profile = load_profile(default_fem_profile())
        from temsim.fem.relay import reference
        plan = dict(mode=normal_default.MODE, geometry="installed", foil_diameter_um=100.,
                    reference=reference(profile), current_A=normal_default.configured_currents(profile))
        old = plan | dict(reference={})
        def match(trial):
            return normal_default.matches_relay(dict(illumination=trial), profile)

        self.assertTrue(match(plan))
        self.assertTrue(match(plan | dict(seed=9001, count=4096)))
        self.assertFalse(match(old))
        self.assertFalse(match(plan | dict(foil_diameter_um=80.)))
        self.assertFalse(match(plan | dict(mode="nano_probe_large_angle")))
        self.assertFalse(match(plan | dict(current_A=plan["current_A"] | {"qpolx": 0.})))
        self.assertFalse(normal_default.matches_relay({}, profile))

    def test_disk_response_for_offset_band_limited_input(self):
        n = 96
        x = (np.arange(n)-n//2)*fit.WIDTH/n
        cx, cy = .143, -.064
        # A constant plus a single Fourier mode. The disk integral is analytic.
        u = 4*np.pi/fit.WIDTH
        image = np.broadcast_to(1+.43*np.cos(u*(x-cx)), (n, n))/n**2
        r = np.asarray(fit.CUTS)
        expected = np.pi*(r/fit.WIDTH)**2*(1.+.43*2*fit.j1(u*r)/(u*r))
        response = fit.disk_gradients(n, cx, cy)
        np.testing.assert_allclose(-(response*image).sum(axis=(1, 2)), expected, atol=1.e-14)

    def test_outer_lobe_merit_has_a_consistent_adjoint(self):
        n = 96
        rng = np.random.default_rng(913)
        x = (np.arange(n)-n//2)*fit.WIDTH/n
        radius = np.hypot(x[None, :], x[:, None])
        image = np.exp(-radius**2/.19)+.02*np.exp(-((radius-1.03)/.08)**2)
        image /= image.sum()
        operators = fit.peak_operators(image, 0., 0.)
        self.assertTrue(len(operators[0]))
        loss = fit.merit(fit.disk_gradients(n, 0., 0.), operators, core=1.5, tail=1., peak=1.8)
        change = rng.normal(size=image.shape)/image.size
        _, gradient = loss(image)
        eps = 1.e-5
        fd = (loss(image+eps*change)[0]-loss(image-eps*change)[0])/(2*eps)
        self.assertAlmostEqual(fd, (change*gradient).sum(), places=7)
