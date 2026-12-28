"""Complex Si [110] exit waves retain crystal orientation, flux and phase."""
import json
import unittest

import numpy as np

from temsim.fem.tem_exit import _illumination, si110_exit, silicon_110_unit


class TEMExitTests(unittest.TestCase):
    def test_repeat_length_and_phase_origin(self):
        atoms, half = silicon_110_unit(40.96)
        period = atoms.cell[2, 2] / 2.
        self.assertAlmostEqual(period, half * 8. / np.sqrt(2.))
        first = atoms.positions[atoms.positions[:, 2] < period]
        second = atoms.positions[atoms.positions[:, 2] > period] - [0., 0., period]
        self.assertEqual(sorted(map(tuple, first.round(7))), sorted(map(tuple, second.round(7))))
        np.testing.assert_allclose(np.unique((first[:, 2] / period).round(8)), [.25, .75])
        pair = first[np.linalg.norm(first[:, :2] - 20.48, axis=1) < half * 2.]
        np.testing.assert_allclose(np.sort(pair[:, 0]) - 20.48, [-half, half])
        np.testing.assert_allclose(pair[:, 1], 20.48)

    def test_vacuum_propagates_coherent_field_and_preserves_flux(self):
        n, pitch = 512, .008
        incident, flat, edge, area = _illumination(n, pitch)
        self.assertAlmostEqual(float(np.sum(incident**2)), 1.)
        self.assertAlmostEqual(float(incident[n//2, n//2]), pitch / np.sqrt(area))
        self.assertTrue(0 < flat < edge < n * pitch / 2.)
        self.assertEqual(float(np.max(incident[0])), 0.)
        wave, meta = si110_exit(300000., pixels=n, pitch_nm=pitch, cells=8, vacuum=True)
        self.assertTrue(np.iscomplexobj(wave))
        self.assertEqual(wave.shape, (n, n))
        self.assertAlmostEqual(meta["transmitted_fraction"], 1., delta=3.e-6)
        # Independent free-space Fresnel transfer, with the same propagation distance.
        q2 = np.fft.fftfreq(n, pitch)**2
        phase = -np.pi * meta["wavelength_nm"] * meta["thickness_nm"] * (q2[:,None] + q2[None,:])
        expected = np.fft.ifft2(np.fft.fft2(incident) * np.exp(1j * phase))
        self.assertLess(np.linalg.norm(wave - expected), 2.e-4)

    def test_allowed_reflections_and_absolute_exit_power(self):
        n, pitch = 512, .008
        wave, meta = si110_exit(300000., pixels=n, pitch_nm=pitch, cells=8)
        json.dumps(meta, allow_nan=False)
        self.assertAlmostEqual(meta["thickness_nm"], 3.07942309, places=7)
        self.assertAlmostEqual(meta["column_separation_nm"], .13609256, places=7)
        self.assertEqual(meta["slices"], 16)
        self.assertEqual((meta["axis_x"], meta["axis_y"]), ("[001]", "[1,-1,0]"))
        self.assertGreater(np.linalg.norm(wave.imag), .1)
        q = np.fft.fftshift(np.fft.fftfreq(n, pitch))
        pattern = np.abs(np.fft.fftshift(np.fft.fft2(wave, norm="ortho")))**2
        self.assertAlmostEqual(float(pattern.sum()), meta["transmitted_fraction"], places=10)
        self.assertTrue(.99 < pattern.sum() < 1.)
        outside = np.hypot(q[:,None], q[None,:]) * 1000. * meta["wavelength_nm"] > meta["cutoff_mrad"]
        self.assertLess(float(pattern[outside].sum()), 1.e-9)
        # In the [110] zone, the (h,-h,l) spot projects to (l,√2 h)/a.
        for h, l in ((1, 1), (-1, -1), (2, 0), (0, 4)):
            with self.subTest(h=h, l=l):
                x, y = np.array([l, np.sqrt(2.) * h]) / meta["lattice_nm"]
                region = np.hypot(q[None,:] - x, q[:,None] - y) < .65
                self.assertGreater(float(pattern[region].sum()), .002)
                j, k = np.unravel_index(np.argmax(pattern * region), pattern.shape)
                np.testing.assert_allclose([q[k], q[j]], [x, y], atol=.55 / (n*pitch), rtol=0.)

    def test_invalid_wave_requests(self):
        for kwargs in (dict(energy_ev=-1.), dict(pixels=211), dict(pixels=128, pitch_nm=.004),
                       dict(pitch_nm=.03), dict(cells=0), dict(cells=1.2)):
            with self.subTest(**kwargs), self.assertRaises(ValueError):
                si110_exit(**({"energy_ev": 300000.} | kwargs))
