"""Atom packing, beam normalization and energy reuse for the Ronchigram foil."""
import json
import unittest

import numpy as np

from temsim.fem.amorphous import CarbonFilm


class CarbonFilmTests(unittest.TestCase):
    def test_three_dimensional_packing_and_deterministic_seed(self):
        film = CarbonFilm(512, .008)
        report = film.summary()
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["atom_count"], len(film.positions_nm))
        self.assertAlmostEqual(report["actual_density_g_cm3"], 2., places=3)
        self.assertGreaterEqual(report["min_separation_nm"], report["exclusion_nm"])
        self.assertTrue(.14 < report["mean_nearest_nm"] < .18)
        self.assertLess(report["max_projected_fourier_fraction"], .1)
        self.assertTrue(np.all(film.positions_nm >= 0.))
        self.assertTrue(np.all(film.positions_nm < [film.width_nm, film.width_nm, film.thickness_nm]))
        # Equal physical boxes reproduce the same atoms despite a new FFT grid.
        other = CarbonFilm(256, .016)
        self.assertEqual(other.summary()["positions_sha256"], report["positions_sha256"])
        self.assertFalse(np.array_equal(CarbonFilm(512, .008, seed=222).positions_nm, film.positions_nm))
        with self.assertRaises(ValueError):
            film.positions_nm[0] = 1.

    def test_vacuum_is_unitary_even_beyond_the_carbon_antialias_cutoff(self):
        # Select one integer reciprocal-space bin above the multislice cutoff.
        from abtem.core.energy import energy2wavelength

        n, k, energy = 128, 56, 300000.
        film = CarbonFilm(n, .01)
        q = k/film.width_nm
        self.assertGreater(q, film.summary()["antialias_cutoff_nm_inv"])
        start, end = film.antialias_mrad(energy)
        self.assertTrue(60. < start < end < 70.)
        wave = .2*np.exp(2j*np.pi*k*np.arange(n)/n)*np.ones((n, 1))
        before = wave.copy()
        out = film.propagate(wave, energy, vacuum=True)
        phase = -np.pi*energy2wavelength(energy)*.1*q*q*film.thickness_nm
        np.testing.assert_allclose(out, wave*np.exp(1j*phase), rtol=1.e-12, atol=1.e-12)
        np.testing.assert_array_equal(wave, before)
        self.assertAlmostEqual(np.linalg.norm(out), np.linalg.norm(wave), places=11)
        self.assertNotIn("_potential", vars(film))

    def test_native_abtem_complex_exit_wave_and_cache(self):
        import abtem

        n, energy, pitch = 128, 300000., .01
        foil = CarbonFilm(n, pitch, thickness_nm=2.)
        x = np.arange(n)-n//2
        # Offset asymmetric input catches x/y transposition and FFT phase errors.
        wave = np.exp(-((x[:, None]-8.)**2+(x[None, :]+6.)**2)/200.)*np.exp(.2j*x[None, :])
        wave /= np.linalg.norm(wave)
        before = wave.copy()
        out = foil.propagate(wave, energy)
        with abtem.config.set({"fft": "numpy", "device": "cpu", "diagnostics.progress_bar": False,
                               "precision": "float64", "antialias.cutoff": .6666666, "antialias.taper": .01}):
            native = abtem.Waves(wave.T.copy(), energy=energy, sampling=pitch*10.)
            control = native.multislice(foil._potential).array.T
        np.testing.assert_allclose(out, control, rtol=1.e-10, atol=1.e-13)
        np.testing.assert_array_equal(wave, before)
        self.assertTrue(.98 < np.linalg.norm(out)**2 < 1.)
        cached = foil._kernels
        scaled = foil.propagate(2j*wave, energy)
        self.assertIs(foil._kernels, cached)
        np.testing.assert_allclose(scaled, 2j*out, rtol=1.e-12, atol=1.e-13)
        other = foil.propagate(wave, energy-1.)
        self.assertIsNot(foil._kernels, cached)
        self.assertGreater(np.linalg.norm(other-out), 1.e-9)
        np.testing.assert_allclose(foil.propagate(wave, energy), out, rtol=1.e-12, atol=1.e-13)

    def test_reject_invalid_inputs(self):
        for kw in ({"thickness_nm": 0.}, {"density_g_cm3": np.nan}, {"seed": -1}):
            with self.assertRaises(ValueError):
                CarbonFilm(128, .006, **kw)
        film = CarbonFilm(128, .006)
        for args in ((np.zeros((64, 64)), 3.e5), (np.zeros((128, 128)), 0.),
                     (np.full((128, 128), np.nan), 3.e5)):
            with self.assertRaises(ValueError):
                film.propagate(*args)
