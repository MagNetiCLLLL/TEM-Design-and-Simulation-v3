"""Exercise the CPU Fourier benchmark and the isolated Si [110] line geometry."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from tools.nanoprobe_total_field import abtem_probe_check as check


class AbtemProbeCheckTests(unittest.TestCase):
    def test_complex_aberrated_pupil_and_orientation(self):
        import abtem

        with abtem.config.set({"fft": "numpy", "device": "cpu"}):
            result = check.compare_pupil(512, .004, check.ABERRATIONS)
        self.assertEqual(result["status"], "PASS")
        self.assertLess(result["complex_l2"], 2.e-4)
        self.assertLess(result["abtem"]["fwhm_x_nm"], result["abtem"]["fwhm_y_nm"])
        self.assertAlmostEqual(result["abtem"]["alpha95_mrad"], result["temsim"]["alpha95_mrad"], places=4)
        json.dumps(result, allow_nan=False)

    def test_centered_silicon_columns_and_four_atomic_planes(self):
        atoms, half_spacing = check._si110(20.48)
        z = atoms.positions[:, 2] / atoms.cell[2, 2]
        np.testing.assert_allclose(np.unique(z.round(9)), [.125, .375, .625, .875])
        self.assertAlmostEqual(2 * half_spacing / 10, .13609, places=4)
        self.assertTrue(np.all((atoms.positions[:, :2] >= 3.) & (atoms.positions[:, :2] <= 17.48)))

    def test_import_requires_complex_amplitude_and_consistent_axes(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "mode.npz"
            meta = dict(schema="temsim-fem-probe-v1", case="unit", field_sha256="mock",
                        wave=dict(representative_energy_eV=300_001.))
            wave = np.zeros((32, 32), complex)
            wave[4, 5] = 1j
            axes = dict(x_nm=np.arange(-16, 16) * .004, q_inv_nm=np.fft.fftshift(np.fft.fftfreq(32, .004)))

            def write(data):
                np.savez(path, metadata_json=json.dumps(meta), amplitude=data, **axes)

            write(wave)
            _, loaded, pitch, energy = check._load_mode(path)
            self.assertEqual(loaded[5, 4], 1j)
            self.assertEqual((pitch, energy), (.04, 300_001.))
            for bad_amplitude in (wave.real, wave * 0., wave * np.nan):
                write(bad_amplitude)
                with self.assertRaises(ValueError):
                    check._load_mode(path)
            axes["q_inv_nm"] *= .1
            write(wave)
            with self.assertRaises(ValueError):
                check._load_mode(path)

    def test_undersampled_detector_rejected_before_multislice(self):
        import abtem

        wave = abtem.Waves(np.ones((512, 512), dtype=np.complex64), sampling=.08, energy=300_000.)
        with self.assertRaisesRegex(ValueError, "antialias"):
            check._line(wave)

    def test_mode_roundtrip_checks_pupil_phase_as_well_as_intensity(self):
        import abtem

        with TemporaryDirectory() as folder, abtem.config.set({"fft": "numpy", "device": "cpu"}):
            path = Path(folder) / "field.npz"
            meta = dict(schema="temsim-fem-probe-v1", case="unit", field_sha256="mock",
                        representative_energy_eV=300_000., wave={})
            pupil = np.zeros((64, 64), complex)
            pupil[33, 36], pupil[30, 29] = 1j, 1.
            amplitude = np.fft.fftshift(np.fft.ifft2(np.fft.ifftshift(pupil)))
            for trial, status in [(pupil, "PASS"), (pupil.conj(), "FAIL")]:
                np.savez(path, metadata_json=json.dumps(meta), amplitude=amplitude, pupil=trial,
                         x_nm=np.arange(-32, 32) * .004, q_inv_nm=np.fft.fftshift(np.fft.fftfreq(64, .004)))
                self.assertEqual(check.check_mode(path)["fft_status"], status)

    def test_projected_line_preserves_flat_power_and_distinguishes_spot_width(self):
        atoms, offset = check._si110(20.48)
        positions = np.linspace(-2 * offset, 2 * offset, 17)
        flat = check._projected_line(np.ones((512, 512)), atoms, positions, .04)
        np.testing.assert_allclose(flat["summed_density_per_nm2"], len(atoms) / 2.048**2)
        x = np.arange(-256, 256) * .004
        for sigma, split in ((.02, True), (.10, False)):
            distribution = np.exp(-.5 * (x[:, None]**2 + x**2) / sigma**2)
            projected = check._projected_line(distribution, atoms, positions, .04)
            self.assertEqual(projected["nominal_columns_both_local_maxima"], split)
            self.assertEqual(projected["imaging_status"], "UNRESOLVED")
