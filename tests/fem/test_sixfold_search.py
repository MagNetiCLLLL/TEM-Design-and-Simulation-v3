"""CPU checks for the Normal search pupil, intensity and adjoint."""
import unittest

import numpy as np

from temsim.fem import large_angle_wave as wave
from tools.nanoprobe_total_field import sixfold_search as search


class SixfoldSearchTests(unittest.TestCase):
    def test_angular_density_matches_explicit_rotated_antipodal_pairs(self):
        rng = np.random.default_rng(35)
        uv = rng.uniform(-.68, .68, (256, 2))
        uv[:80] = [.96, .12]
        uv = np.vstack((uv, -uv))
        w = np.tile(rng.uniform(.5, 1.5, 256), 2)
        w /= w.sum()
        rotated = []
        for angle in np.arange(16)*np.pi/16:
            c, s = np.cos(angle), np.sin(angle)
            rotated.append(uv @ [[c, s], [-s, c]])
        axis = np.linspace(-1.25, 1.25, 321)
        points = np.stack(np.meshgrid(axis, axis), axis=-1).reshape(-1, 2)
        expected = wave._density(np.vstack(rotated), np.tile(w/16, 16), points, 1.)
        np.testing.assert_allclose(search.angular_density(uv, w).ravel(), expected,
                                   rtol=1.e-11, atol=1.e-16)

    def _response(self):
        rng = np.random.default_rng(137)
        n = 64
        axis, q = wave._axes(n, .05)
        grid = np.nonzero(np.hypot(q, q[:, None]) < 4.)
        de = np.array([-.35, .2])
        amp = rng.uniform(.5, 1., (2, len(grid[0])))
        amp /= np.linalg.norm(amp)
        phase = rng.normal(size=(len(grid[0]), 6))
        step = np.array([.23, -.17])
        shifts = [(1, -2), (-2, -1)]
        kernels = np.zeros((2, n, n))
        for k, (dy, dx) in enumerate(shifts):
            kernels[k, 0, 0] = .3
            kernels[k, dy, dx] = .7
        evaluate = search.response_wave(n, grid, phase, amp, de, np.fft.fft2(kernels))
        reference = np.zeros((n, n))
        for weight, energy, shift in zip(amp, de, shifts):
            pupil = np.zeros((n, n), complex)
            angle = (phase[:, :3] + energy*phase[:, 3:]) @ np.r_[1., step]
            pupil[grid] = weight*np.exp(1j*angle)
            intensity = abs(wave._wave(pupil))**2
            reference += .3*intensity + .7*np.roll(intensity, shift, axis=(0, 1))
        return axis, evaluate, step, reference

    def test_asymmetric_kernels_translate_intensities_before_summing_energies(self):
        _, evaluate, step, expected = self._response()
        image = evaluate(step)
        self.assertAlmostEqual(image.sum(), 1., places=13)
        np.testing.assert_allclose(image, expected, atol=1.e-15)

    def test_cpu_adjoint_matches_finite_differences_for_each_image_term(self):
        axis, evaluate, step, image = self._response()
        eps = 1.e-6
        for radial, h3, h6, peak in np.eye(4):
            with self.subTest(radial=radial, h3=h3, h6=h6, peak=peak):
                cost = search.image_merit(axis, radial*np.arange(1., 10.), h3, h6, peak)
                loss, grad = evaluate(step, cost)
                self.assertAlmostEqual(loss, cost(image)[0], places=12)
                numerical = [(cost(evaluate(step+d))[0]-cost(evaluate(step-d))[0])/(2*eps)
                             for d in eps*np.eye(len(step))]
                np.testing.assert_allclose(grad, numerical, rtol=2.e-6, atol=1.e-8)

    def test_checkpoint_replays_only_a_series_objective_trim(self):
        root = search.PRIOR.parent/"normal_sixfold"
        record = search.load_profile(root/"checkpoint.json")
        profile = search.load_profile(search.default_fem_profile())
        a, b = search.settings(profile, record)
        self.assertEqual(a, search.load_profile(root/"shifted.json"))
        self.assertEqual(b, search.load_profile(root/"relay.json"))
        delta = {k: v-a["current_A"][k] for k, v in b["current_A"].items()
                 if v != a["current_A"][k]}
        self.assertEqual(len(delta), 2)
        for k, v in delta.items():
            self.assertTrue(k.startswith("objective_lens/"))
            self.assertAlmostEqual(v, record["fine_ol_A"], places=14)
        with self.assertRaises(ValueError):
            search.settings(profile, dict(record, start_A=record["stages"][0]["accepted_A"][0]))
