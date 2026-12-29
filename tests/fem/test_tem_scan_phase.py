"""Analytic checks on the weak phase diagnostic, independent of the Si potential."""
import unittest

import numpy as np

from tools.nanoprobe_total_field import tem_scan_phase as scan


class PhaseTests(unittest.TestCase):
    def test_quadrature_has_forward_jacobian_and_aperture(self):
        h = np.zeros((2, 3, 2), complex)
        h[0, 1, 0], h[1, 1, 0] = .1, .2j
        phase = np.zeros((1, 2), complex)
        phase[0, 1] = 2.
        k = np.array([.2+.1j, 2.+0j])
        out, w = scan.angular_transform(k, h, phase)
        self.assertAlmostEqual(out[0], .22+.08j)
        self.assertAlmostEqual(w[0], np.sqrt(1.1*.8)*np.exp(-.1j))
        self.assertEqual(w[1], 0.)

    def test_impulse_against_small_direct_sum(self):
        source = (np.arange(8)-3.5)*.15
        camera = np.array([-.23, .11, .42])
        side = 16

        def angular(k):
            return k*(1.+.02j), np.exp(-.02j*abs(k)**2)*(abs(k) < 1.9)

        measured = scan._impulse(camera, source, angular, side)
        q = np.fft.fftfreq(side, d=.15)
        k = (q[None, :]+1j*q[:, None]).ravel()
        projected, weight = angular(k)
        for i, j in ((1, 5), (2, 2), (4, 27), (7, 52)):
            y = camera[i%3]+1j*camera[i//3]
            r = source[j%8]+1j*source[j//8]
            phase = 2j*np.pi*(projected*y.conjugate()-k*r.conjugate()).real
            expected = np.sum(weight*np.exp(phase))/(.15*side)**2
            self.assertAlmostEqual(measured[i, j], expected, places=12)

    def test_signed_motion_and_phase_offset(self):
        grid = np.zeros((scan.DETECTOR**2, scan.PATCH, scan.PATCH))
        grid[0, 2, 6] = 1.
        moves = np.array([[0, 0], [2, -1]])
        matrix = scan.design(grid, moves)
        np.testing.assert_allclose(matrix.sum(axis=1), 0., atol=1.e-14)
        side = scan.PATCH+4
        self.assertEqual(matrix[0].argmax(), 4*side+8)
        self.assertEqual(matrix[scan.DETECTOR**2].argmax(), 5*side+6)

    def test_ridge_is_independent_of_object_positions(self):
        m = np.array([[3., 0.], [0., 1.], [0., 0.]])
        estimate = scan._inverse(m, .1) @ np.array([3., 2., -9.])
        np.testing.assert_allclose(estimate, [9./9.09, 2./1.09])


if __name__ == "__main__":
    unittest.main()
