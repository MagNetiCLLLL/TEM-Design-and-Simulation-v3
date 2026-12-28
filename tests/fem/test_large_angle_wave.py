"""Mapped-pupil checks independent of a calibrated FEM field."""
import json
import unittest

import numpy as np
from scipy.constants import e, h

from temsim.fem.diffraction import calculate_probe, wavelength_nm
from temsim.fem.large_angle_wave import reconstruct
from tools.nanoprobe_total_field.probe_diffraction_reference import airy_reference


def rays(count=1400, distortion=0.):
    """Uniform disk with a controllable threefold angular distortion."""
    k = np.arange(count//2)
    z = np.sqrt((k+.5)/len(k))*np.exp(1j*k*np.pi*(np.sqrt(5.)-1.))
    z = np.r_[z, -z]
    incident = np.column_stack((z.real, z.imag))
    v = z+distortion*np.conj(z)**2
    sine = np.sin(.035)*np.column_stack((v.real, v.imag))
    slopes = sine/np.sqrt(1.-np.sum(sine**2, axis=1))[:, None]
    return dict(entrance=np.column_stack((np.zeros_like(incident), .00012*incident)),
                end=np.column_stack((np.zeros_like(slopes), slopes)),
                current_uA=np.full(count, 6.e-4/count),
                energy_eV=np.full(count, 300000.), axial_field_T=0.)


def run(data, **kwargs):
    return reconstruct(data, pixels=384, pitch_nm=.006, map_order=4, phase_order=6, **kwargs)


class LargeAngleWaveTests(unittest.TestCase):
    def test_airy_limit_and_absolute_current(self):
        m, image = run(rays())
        expected = airy_reference(300., 35.)
        json.dumps(m, allow_nan=False)
        self.assertAlmostEqual(image.sum(), .0006, places=12)
        self.assertAlmostEqual(m["sample_pA"], 600.)
        self.assertAlmostEqual(m["fwhm_nm"], expected["fwhm_nm"], delta=.0008)
        self.assertAlmostEqual(m["d95_nm"], expected["d95_nm"], delta=.01)
        self.assertAlmostEqual(m["alpha95_mrad"], 35.*np.sqrt(.95), delta=.25)
        self.assertEqual(m["modes"], 1)
        self.assertFalse(m["folded"])

    def test_non_circular_support_and_branch_rejection(self):
        m, _ = run(rays(distortion=.32))
        mode = m["mode_diagnostics"][0]
        self.assertGreater(mode["max_edge_inv_nm"]/mode["min_edge_inv_nm"], 1.8)
        self.assertGreater(m["min_jacobian"], 0.)
        with self.assertRaisesRegex(ValueError, "Folded"):
            run(rays(distortion=.68))

    def test_energy_and_residuals_enter_once(self):
        sample = rays(800)
        paired = {k: np.concatenate([v, v]) if isinstance(v, np.ndarray) else v
                  for k, v in sample.items()}
        paired["current_uA"] *= .5
        paired["end"][:800, 0] = -60.e-12
        paired["end"][800:, 0] = 60.e-12
        offsets, ungrouped = run(paired)
        self.assertAlmostEqual(offsets["residual_rms_nm"], .06, places=8)
        paired["energy_eV"][800:] += 1.
        channels, grouped = run(paired, energy_bins=2)
        self.assertEqual(channels["modes"], 2)
        self.assertAlmostEqual(channels["energy_sigma_eV"], .5)
        self.assertLess(channels["residual_rms_nm"], 1.e-10)
        self.assertLess(channels["mode_diagnostics"][0]["translation_rms_nm"], 1.e-10)
        self.assertAlmostEqual(channels["d50_nm"], offsets["d50_nm"], delta=.002)
        self.assertAlmostEqual(grouped.sum(), ungrouped.sum(), places=12)
        self.assertGreater(channels["d50_nm"], .10)

    def test_deterministic_phase_does_not_blur_again(self):
        sample = rays()
        uv = sample["entrance"][:, 2:]/.00012
        sample["end"][:, :2] = uv*(np.sum(uv**2, axis=1)[:, None]*1.e-10)
        m, image = run(sample)
        _, alone = run(sample, include_residuals=False)
        np.testing.assert_allclose(image, alone, atol=1.e-18)
        self.assertGreater(m["d50_nm"], .05)
        self.assertLess(m["phase_residual_rms_nm"], 1.e-10)

    def test_128_energy_channels_are_specific_to_large_angle(self):
        sample = rays(16384)
        # Every energy occurs 128 times. A single coherent group must keep
        # its complete population and charge, independent of row order.
        energy = np.repeat(np.linspace(299999., 300001., 128), 128)
        sample["energy_eV"] = np.random.default_rng(91).permutation(energy)
        metrics, image = reconstruct(sample, pixels=128, pitch_nm=.006, map_order=4,
                                     phase_order=6, energy_bins=128)
        self.assertEqual(metrics["modes"], 128)
        for mode in metrics["mode_diagnostics"]:
            self.assertAlmostEqual(mode["current_uA"], .0006/128.)
            self.assertAlmostEqual(mode["effective_rays"], 128.)
        self.assertAlmostEqual(image.sum(), .0006, places=12)
        with self.assertRaisesRegex(ValueError, "128 energy"):
            run(sample, energy_bins=129)
        with self.assertRaisesRegex(ValueError, "64 energy"):
            calculate_probe(sample["end"], sample["current_uA"], sample["energy_eV"], energy_bins=96)

    def test_symmetric_gauge_matches_the_same_canonical_pupil(self):
        sample = rays()
        sample["end"][:, :2] = sample["entrance"][:, 2:]*1.e-6
        _, free = run(sample)
        sample["axial_field_T"] = 2.6
        end = sample["end"]
        slopes = end[:, 2:]
        sine = slopes/np.sqrt(1.+np.sum(slopes**2, axis=1))[:, None]
        sine += (.5e-9*e/h*sample["axial_field_T"]*wavelength_nm(300000.)
                 *np.column_stack((-end[:, 1], end[:, 0])))
        end[:, 2:] = sine/np.sqrt(1.-np.sum(sine**2, axis=1))[:, None]
        _, magnetic = run(sample)
        np.testing.assert_allclose(magnetic, free, atol=1.e-16)

    def test_invalid_or_unresolved_inputs(self):
        sample = rays()
        sample["current_uA"][0] = -1.
        with self.assertRaisesRegex(ValueError, "positive"):
            run(sample)
        with self.assertRaisesRegex(ValueError, "pitch"):
            reconstruct(rays(), pixels=128, pitch_nm=.04)
