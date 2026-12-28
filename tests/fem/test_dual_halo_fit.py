"""Unit checks for the constrained Normal B outer-current search."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import dual_halo_fit as fit


class DualHaloFitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        n = 96
        axis = (np.arange(n)-n//2)*fit.WIDTH/n
        cls.sigma = .22
        # Shift the peak off the original pixel grid, but onto the fine
        # peak-search lattice. The disk and half-width must follow it.
        image = np.exp(-.5*((axis-.124)**2 + (axis[:, None]+.092)**2)/cls.sigma**2)
        cls.image = image/image.sum()
        cls.ops = fit.operators(cls.image, axis)

    def test_radial_integral_and_ring_match_a_gaussian(self):
        values = np.einsum("ijk,jk->i", self.ops[0], self.image)
        radii = np.array([.0775, .392, .5, .75, 1., 1.25, 1.5, 2.])
        expected = np.exp(-.5*(radii/self.sigma)**2)
        np.testing.assert_allclose(1.+values[:8], expected, atol=1.e-11)
        peak = 1./(2*np.pi*self.sigma**2)
        self.assertAlmostEqual(values[8], peak*(np.exp(-.5*(.0248/self.sigma)**2)-.5), places=10)

    def test_remote_peak_and_core_adjoint(self):
        objective = fit.cost(self.ops, fit.SEARCH["beam1"][2])
        direction = np.random.default_rng(114).normal(size=self.image.shape)*1.e-5
        direction -= direction.mean()
        delta = 1.e-5
        slope = (objective(self.image+delta*direction)[0]-objective(self.image-delta*direction)[0])/(2*delta)
        expected = float(np.sum(objective(self.image)[1]*direction))
        self.assertAlmostEqual(slope, expected, delta=1.e-6)

    def test_all_branches_penalise_fifth_and_higher_orders_and_outer_current(self):
        options = dict(fit.SEARCH)
        options.update({k: (v.target, v.orders, v.weights, v.cap) for k, v in fit.PUPIL_SEARCH.items()})
        for key, (target, terms, weights, cap) in options.items():
            with self.subTest(branch=key):
                self.assertTrue(29. <= target <= 31.)
                self.assertEqual(len(terms), 4)
                self.assertEqual(len(weights), 10)
                self.assertGreater(min(terms[1], weights[0], weights[1], weights[4], weights[8], weights[9], cap), 0.)

    def test_export_matches_only_the_final_pair(self):
        original = dict(C1=-7.27, C2=-1.01, C3=3.)
        with patch.object(fit.dg, "pencil_scan", return_value=[dict(C1=-7.28, C2=-1.012)]) as match:
            self.assertEqual(fit.export_pair(None, original, None), dict(C1=-7.27, C2=-1.01))
            with self.assertRaises(ValueError):
                fit.export_pair(None, original, np.nan)
            self.assertEqual(fit.export_pair(None, original, -1.012), dict(C1=-7.28, C2=-1.012))
            match.assert_called_once_with(None, -7.27, -1.01, [-1.012])
        self.assertEqual(original, dict(C1=-7.27, C2=-1.01, C3=3.))


class FullPupilTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        start, cache = folder/"start.json", folder/"gun.npz"
        profile = fit.nf.load_profile(fit.nf.default_fem_profile())
        settings = fit.dg.configuration(profile, -7.27, -1.01, np.ones(len(fit.nf.SCALES)))
        start.write_text(json.dumps(settings), encoding="utf-8")
        cache.write_bytes(b"test cache identity")
        np.savez(folder/"landings.npz", entrance=np.zeros((4, 4)), end=np.zeros((4, 4)), entrance_z_m=.860,
                 current_uA=np.full(4, .0002), energy_eV=np.full(4, 300000.), ray_ids=np.arange(4),
                 parent_ids=np.array([1, 1, 2, 2]))
        source = dict(method="normal-rotated-angular-quadrature-v1", seed=fit.SEED, base_count=fit.COUNT,
                      count=fit.COUNT, azimuths=1, base_c2_survivors=4, gun_cache_sha256=fit.nw._sha(cache))
        split = dict(schema="split-condenser-v2", return_plate=True, pitch_mm=.5,
                     section_local_zr_mm=dict(midplate=[]), basis_sha256=["a"*64, "b"*64])
        plan = dict(current_A=fit.dual_gap_drives(profile, start), reference=fit.nw.reference(profile),
                    geometry="split_return", count=fit.COUNT, seed=fit.SEED, field_sha256="c"*64,
                    mode="nano_probe", foil_diameter_um=100., round_only=False, split=split)
        relative = dict(status="PASS", intervals=dict(c2_to_c3=dict(waist_z_mm=[]),
                                                     relay=dict(waist_z_mm=[600., 1030., 1212., 1502.])))
        gun = dict(status="PASS", intervals=dict(tip_to_gun_exit=dict(median_crossings=1)))
        self.report = dict(schema="temsim-normal-transport-v1", emitted=fit.COUNT, sample=4, C2_transmitted=4,
                           C2_transmitted_nA=.8, sample_nA=.8, field_sha256=plan["field_sha256"],
                           illumination=plan, source_sampling=source, source_sha256=profile["source_phase_current_sha256"],
                           relative_crossovers=relative, gun_crossovers=gun, relay_sha256=fit.nw._sha(start),
                           landings_sha256=fit.nw._sha(folder/"landings.npz"))
        self.args = profile, folder, start, cache

    def load(self):
        (self.args[1]/"result.json").write_text(json.dumps(self.report), encoding="utf-8")
        return fit.load_pupil(*self.args)

    def test_load_full_unrotated_pupil_and_reject_reweighted_beam(self):
        rays, provenance = self.load()
        self.assertEqual(provenance["rays"], 4)
        np.testing.assert_array_equal(rays["current_uA"], np.full(4, .0002))
        self.report["sample_nA"] = .81
        with self.assertRaises(ValueError):
            self.load()

    def test_reject_mismatched_origin(self):
        source = self.report["source_sampling"]
        for section, key, other in [(source, "seed", 13), (source, "azimuths", 2),
                                    (source, "gun_cache_sha256", "wrong"), (self.report, "relay_sha256", "wrong"),
                                    (self.report, "landings_sha256", "wrong")]:
            with self.subTest(key=key), patch.dict(section, {key: other}), self.assertRaises(ValueError):
                self.load()
