"""Numerical controls for the specimen-plane FEM pupil model."""
import json
import unittest

import numpy as np
from scipy.constants import e, h

from temsim.fem.diffraction import calculate_probe, coherent_probe, wavelength_nm
from tools.nanoprobe_total_field.probe_diffraction_reference import airy_reference


def disk(n=800):
    """Antipodal equal-area samples, expressed as mechanical slopes."""
    i = np.arange(n//2)
    azimuth = (np.sqrt(5.)-1)*np.pi*i
    u = np.sqrt((i+.5)/len(i))[:, None] * np.column_stack((np.cos(azimuth), np.sin(azimuth)))
    uv = np.vstack((u, -u))
    sine = uv*np.sin(.03)
    slopes = sine / np.sqrt(1.-np.sum(sine**2, axis=1))[:, None]
    return np.column_stack((np.zeros_like(slopes), slopes)), np.full(n, 1.e-4/n), uv


def settings(**kwargs):
    return dict(dict(axial_field_T=0., pupil_edge_mrad=30., pixels=256, pitch_nm=.008), **kwargs)


class DiffractionTests(unittest.TestCase):
    def test_airy_current_widths_and_direction_percentiles(self):
        analytical = airy_reference(300., 30.)
        for n, dx in [(256, .008), (512, .004)]:
            q = np.fft.fftshift(np.fft.fftfreq(n, dx))
            pupil = np.hypot(q[:, None], q)*wavelength_nm(300000.) <= np.sin(.03)
            amplitude = pupil * np.sqrt(1.2e-4 / pupil.sum())
            result = coherent_probe(amplitude, dx, 300000.)
            m = result.metrics
            self.assertAlmostEqual(m["sample_pA"], 120.)
            self.assertTrue(m["reliable"], m["warnings"])
            self.assertAlmostEqual(m["fwhm_nm"], analytical["fwhm_nm"], delta=.0003)
            self.assertAlmostEqual(m["d95_nm"], analytical["d95_nm"], delta=.003)
            self.assertLess(m["d50_nm"], m["d80_nm"])
            self.assertLess(m["d80_nm"], m["d95_nm"])
            self.assertAlmostEqual(m["alpha95_mrad"], np.arcsin(np.sqrt(.95)*np.sin(.03))*1000, delta=.15)
            self.assertLess(m["alpha95_mrad"], m["sampled_edge_mrad"])
            self.assertAlmostEqual(result.intensity.sum(), result.far_field.sum(), places=15)
            recovered = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(result.amplitude), norm="ortho"))
            np.testing.assert_allclose(recovered, amplitude, atol=1e-18)
            json.dumps(m, allow_nan=False)

    def test_gradient_phase_sign_and_no_duplicate_blur(self):
        end, weight, uv = disk()
        r2 = np.sum(uv**2, axis=1)
        end[:, :2] = 1e-9*uv*(np.array([.05, -.01]) + .08*r2[:, None])
        reference = calculate_probe(end, weight, 300000., include_residuals=False, **settings())
        result = calculate_probe(end, weight, 300000., **settings())
        np.testing.assert_allclose(result.intensity, reference.intensity, atol=1e-19)
        radius = np.sin(.03)/wavelength_nm(300000.)
        x, y = np.meshgrid(result.q_inv_nm/radius, result.q_inv_nm/radius)
        cycles = radius*(.025*x*x - .005*y*y + .02*(x*x+y*y)**2)
        expected = np.sqrt(result.far_field) * np.exp(-2j*np.pi*cycles)
        np.testing.assert_allclose(result.representative_pupil, expected, atol=1e-16)
        diagnostic = result.metrics["mode_diagnostics"][0]
        self.assertLess(diagnostic["holdout_rms_nm"], 1e-12)
        self.assertLess(diagnostic["residual_rms_nm"], 1e-12)
        self.assertGreater(result.metrics["d50_nm"], .07)

    def test_source_translation_mixture_and_distinct_chromatic_channels(self):
        end, weight, _ = disk(400)
        flat = calculate_probe(end, weight, 300000., **settings())
        two = np.vstack((end, end))
        two[:400, 0], two[400:, 0] = -.064e-9, .064e-9
        weights = np.tile(weight/2, 2)
        blurred = calculate_probe(two, weights, 300000., **settings())
        # Keep the same sample count for the adaptive KDE bandwidth.
        base = calculate_probe(two, weights, 300000., include_residuals=False, **settings())
        expected = .5*(np.roll(base.intensity, -8, axis=1)+np.roll(base.intensity, 8, axis=1))
        np.testing.assert_allclose(blurred.intensity, expected, atol=1e-18)
        np.testing.assert_allclose(blurred.far_field, base.far_field, atol=1e-18)
        self.assertTrue(any("multiple lobes" in s for s in blurred.metrics["warnings"]))
        # Two groups have the same geometry but different wavelengths. Their
        # power sums are invariant to a phase gauge chosen per energy.
        energy = np.repeat([200000., 300000.], 400)
        mixed = calculate_probe(two, weights, energy, energy_bins=2, **settings())
        second = calculate_probe(end, weight, 200000., **settings())
        expected = .5*(np.roll(second.intensity, -8, axis=1)+np.roll(flat.intensity, 8, axis=1))
        np.testing.assert_allclose(mixed.intensity, expected, atol=1e-18)
        np.testing.assert_allclose(mixed.far_field, .5*(flat.far_field+second.far_field), atol=1e-18)
        self.assertIsNone(mixed.amplitude)
        self.assertAlmostEqual(np.sum(abs(mixed.representative_amplitude)**2), weight.sum()/2)
        self.assertEqual(mixed.metrics["modes"], 2)
        self.assertAlmostEqual(mixed.metrics["sample_pA"], 100.)
        by_id = calculate_probe(two, weights, energy, mode_ids=np.repeat([0, 1], 400), **settings())
        np.testing.assert_allclose(mixed.intensity, by_id.intensity, atol=1e-18)

    def test_weighted_pupil_conserves_flux_and_preserves_tilt(self):
        end, current, uv = disk()
        uniform = calculate_probe(end, current, 300000., **settings())
        weighted = calculate_probe(end, current*(1.+.85*uv[:, 0]), 300000., **settings())
        self.assertAlmostEqual(uniform.metrics["fwhm_nm"], .03377, delta=.001)
        self.assertAlmostEqual(weighted.metrics["sample_pA"], 100.)
        self.assertGreater(weighted.metrics["angular_axis_xyz"][0], .003)
        self.assertGreater(weighted.far_field[:, 129:].sum(), weighted.far_field[:, :128].sum())
        self.assertEqual(weighted.metrics["pupil_edge_mrad"], 30.)
        self.assertLess(weighted.metrics["effective_rays"], len(current))

    def test_symmetric_gauge_and_quoted_sampling_limits(self):
        end, w, uv = disk(38)
        end[:, :2] = uv * .02e-9
        shift = (-e/h*1e-9)*np.column_stack((-end[:, 1], end[:, 0]))
        explicit = calculate_probe(end, w, 300000., canonical_shift_inv_nm=shift, pixels=256)
        uniform_b = calculate_probe(end, w, 300000., axial_field_T=2., pixels=256)
        np.testing.assert_allclose(explicit.representative_pupil, uniform_b.representative_pupil)
        self.assertIsNone(uniform_b.metrics["pupil_edge_mrad"])
        self.assertFalse(uniform_b.metrics["reliable"])
        self.assertTrue(any("sparse" in w for w in uniform_b.metrics["warnings"]))
        self.assertAlmostEqual(uniform_b.metrics["sample_pA"], 100.)
        json.dumps(uniform_b.metrics, allow_nan=False)

    def test_rotational_displacement_is_not_scalar_phase(self):
        end, w, uv = disk()
        end[:, :2] = .04e-9*np.column_stack((-uv[:, 1], uv[:, 0]))
        result = calculate_probe(end, w, 300000., **settings())
        self.assertTrue(any("non-gradient" in s for s in result.metrics["warnings"]))
        self.assertGreater(result.metrics["mode_diagnostics"][0]["residual_rms_nm"], .02)

    def test_invalid_data_and_unresolved_sampling(self):
        end, weight, _ = disk(80)
        for options in (dict(ray_ids=np.zeros(80, int)), dict(mode_ids=np.arange(80)),
                        dict(canonical_shift_inv_nm=np.zeros((80, 2))), dict(phase_order=8),
                        dict(pupil_edge_mrad=20.), dict(pitch_nm=.04)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                calculate_probe(end, weight, 300000., **settings(**options))
        with self.assertRaises(ValueError):
            calculate_probe(end, -weight, 300000.)
        with self.assertRaises(ValueError):
            calculate_probe(np.zeros_like(end), weight, 300000., **settings())
        with self.assertRaises(ValueError):
            coherent_probe(np.zeros((64, 64)), .004, 300000.)
        with self.assertRaises(ValueError):
            coherent_probe(np.ones((64, 64)), .004, -1.)
