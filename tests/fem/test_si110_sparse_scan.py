"""Verify exact omission of zero-weight Si scan padding, including integer shots."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import si110_scattering as scan
from temsim.fem.detector_counts import sample_electrons
from temsim.fem.diffraction import wavelength_nm
from temsim.fem.tem_exit import silicon_110_unit


class SparseScanTests(unittest.TestCase):
    def test_disjoint_offsets_keep_even_a_tiny_nonzero_tail(self):
        mix = scan.translation_matrix(3, 7, [[0., 0.], [.051, -.049]], [1.-1.e-14, 1.e-14], .01)
        used = scan._used_offsets(mix)
        self.assertLess(len(used), mix.shape[1])
        self.assertTrue(np.any(mix[:, used].data < 1.e-14))
        raster = np.random.default_rng(11).random((mix.shape[1], 19))
        np.testing.assert_array_equal(mix @ raster, mix[:, used] @ raster[used])

    def test_multislice_and_shot_counts_match_full_padded_scan(self):
        # A small actual four-plane Si specimen. Unequal offsets in X and Y
        # exercise the row-major index map and the final partial FFT batch.
        n, pitch, energy, current = 128, .0125, 300_000., 1.4e-4
        q = np.fft.fftshift(np.fft.fftfreq(n, pitch))
        pupil = (np.hypot(q[:, None], q)*wavelength_nm(energy) < .012).astype(complex)
        atoms, half = silicon_110_unit(n*pitch*10.)
        axis = np.array([-half, 0., half])/10.
        shifts = np.array([[0., 0.], [.019, -.026], [-.020, .010]])
        modes = [(pupil, dict(energy_eV=energy, current_uA=current), shifts, np.array([.3, .2, .5]))]
        source = modes, atoms, atoms.cell[2, 2], axis, axis[2], current, {}

        def evaluate():
            result, = scan.exit_modes({}, None, samples=3, bins=1, pixels=n, pitch_nm=pitch)
            return result

        with patch.object(scan, "_scan_source", return_value=source):
            _, theta, sparse, _ = evaluate()
            with patch.object(scan, "_used_offsets", side_effect=lambda m: np.arange(m.shape[1])):
                _, all_theta, dense, _ = evaluate()
        np.testing.assert_array_equal(theta, all_theta)
        np.testing.assert_array_equal(sparse, dense)
        for a, b in zip(sample_electrons(sparse, current, 1000., np.random.default_rng(4721)),
                        sample_electrons(dense, current, 1000., np.random.default_rng(4721)), strict=True):
            np.testing.assert_array_equal(a, b)
