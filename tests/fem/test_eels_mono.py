"""Checks for fixed-mesh open-beam line measurements."""

from unittest import TestCase
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import eels_line_response as ls


class LineTests(TestCase):
    def test_half_height_span_includes_subsidiary_islands(self):
        x = np.arange(-5, 6, dtype=float)
        y = np.array([-1, 6, 0, 0, 4, 10, 4, 0, 5, 0, 0], dtype=float)
        line = ls.line(x, y, np.ones_like(x, bool))
        self.assertEqual(line["regions"], 3)
        self.assertEqual(line["outer_ev"], 7)
        self.assertAlmostEqual(line["fwhm_ev"], 5 / 3)
        self.assertIsNone(ls.line(x, y, x >= 0)["fwhm_ev"])

    def test_quantile_shape_has_high_kinetic_tail_on_left(self):
        axis = np.arange(-3.0, 4.0)
        counts = np.array([2., 0, 0, 8, 0, 0, 0])
        left = ls.binned_shape(axis, counts)
        right = ls.binned_shape(axis, counts[::-1])
        self.assertAlmostEqual(left["q10_ev"], -3.0)
        self.assertLess(left["skew"], 0)
        self.assertAlmostEqual(left["skew"], -right["skew"])
        self.assertAlmostEqual(ls.binned_shape(axis, counts + counts[::-1])["skew"], 0.0)
        for invalid in (-counts, counts * 0):
            with self.assertRaises(ValueError):
                ls.binned_shape(axis, invalid)

    def test_pixel_integrated_point_has_finite_width(self):
        pitch = 0.014
        axis = (np.arange(2048) - 1024 + 0.5) * pitch / 13.28
        packet = dict(reference_loss_ev=axis, reference_x_mm=axis * 13.28,
                      loss_axis_ev=axis, calibrated=np.ones(len(axis), bool))
        r = dict(pitch_um=14, pixels=2048, active_height_mm=0.8,
                 sensor=dict(psf_fwhm_px=ls.eels_sensor.PSF_FWHM_PX))
        fwhm = ls.detector_limit(r, packet)["fwhm_ev"]
        self.assertGreater(fwhm, 0.0028)
        self.assertLess(fwhm, 0.0032)

    def test_source_variance_respects_correlation_and_finite_acceptance(self):
        r = {"column": {"reference_ev": 1000.}, "sensor": {"peak_ev": 0.0}}
        energy = np.array([1000.5, 1000., 999.5, 997.])
        packet = dict(specimen_incident_ev=energy, energy_ev=energy, pixel=np.array([0, 1, 2, -1]),
                      loss_axis_ev=np.array([-.51, 0., .51]))
        result = ls.source_effects(r, packet)
        self.assertEqual(result["excluded"], 1)
        self.assertGreater(result["incident_sigma_ev"], result["accepted_sigma_ev"])
        self.assertGreater(result["twice_covariance_ev2"], 0)
        self.assertAlmostEqual(result["accepted_sigma_ev"]**2 + result["residual_sigma_ev"]**2
                               + result["twice_covariance_ev2"], result["channel_sigma_ev"]**2)

    def test_only_energy_changes_in_paired_inputs(self):
        general = dict(stable_focus=True, target_um_ev=13280, slit_ev=None, guard_gap_mm=.022, field={},
                       sensor=dict(uncalibrated_hits=0, psf_fwhm_px=ls.eels_sensor.PSF_FWHM_PX,
                                   read_noise_e=ls.eels_sensor.READ_NOISE_E), events=dict(field_domain=0))
        for key in ("drives_a", "pitch_um", "pixels", "active_height_mm", "slit_centre_mm",
                    "slit_gap_um", "dispersion_um_ev", "strip_centre_loss_ev", "path_step_mm"):
            general[key] = 1
        column = dict(source_sampling={}, emitted=2, gun_exit=2, C2_transmitted=2, sample=2, reference_ev=11.,
                      source_sha256="a", incident_sha256="b", illumination_mesh={}, paths_sha256="c", projector={})
        m = dict(general, column=dict(column, specimen=dict(model="vacuum", mono_ev=11.)))
        r = dict(general, column=dict(column, specimen=dict(model="vacuum")))
        common = dict(specimen_ids=[1, 2], specimen_out_mm=np.zeros((2, 4)), specimen_current_uA=[1., 2.],
                      loss_axis_ev=[0., 1.], calibrated=[True, True], reference_loss_ev=[0., 1.],
                      reference_x_mm=[0., 2.], noise_e=np.array([.1, -.1]))
        mono = dict(common, pre_calibration_ev=np.array([10., 12.]), specimen_incident_ev=np.array([11., 11.]))
        spread = dict(common, specimen_incident_ev=np.array([10., 12.]))
        with patch.object(ls.eels_mesh, "fixed_column", return_value=True), patch.object(ls.eels_mesh, "is_fixed", return_value=True):
            ls.paired_check(m, mono, r, spread)
            for change in (dict(noise_e=[0, 0]), dict(specimen_out_mm=np.ones((2, 4))),
                           dict(specimen_incident_ev=np.array([10., 13.]))):
                with self.assertRaises(ValueError):
                    ls.paired_check(m, mono, r, dict(spread, **change))
            with self.assertRaises(ValueError):
                ls.paired_check(m, mono, dict(r, drives_a=2), spread)
