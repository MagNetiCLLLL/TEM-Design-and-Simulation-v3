"""Independent transfer, finite-pair and bounded-gain checks for Ideal Coil."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import mu_0

from tools.nanoprobe_total_field import calibrate_coil_projection as optics
from tools.nanoprobe_total_field import coil_projection_limit as bounds


class RoundTransferTests(unittest.TestCase):
    def test_drift_and_immersed_solenoid(self):
        length = 80.
        data = optics.audit(np.zeros(3201), step=.05, start=0.)
        np.testing.assert_allclose(data["transfer"], [[1., length], [0., 1.]], atol=1.e-11)
        rate = np.pi/2./length
        for sign in (-1, 1):
            data = optics.audit(np.full(3201, rate*sign), step=.05, start=0.)
            np.testing.assert_allclose(data["transfer"], [[0., 1./rate], [-rate, 0.]], atol=1.e-11)
            # Zero mechanical slope in a uniform solenoid stays at the initial radius.
            self.assertAlmostEqual(data["lab_position_gain_norm"], 1., places=10)
            self.assertAlmostEqual(data["camera_length_mm"], 1./rate, places=10)

    def test_camera_conjugate_not_counted_as_intermediate(self):
        rates = np.full(20001, np.pi/10.)
        result = optics.audit(rates, .005, 100.)
        np.testing.assert_allclose(result["intermediate_images_mm"], [110., 120., 130., 140.])
        self.assertAlmostEqual(result["image_residual_b_mm"], 0., places=9)
        self.assertAlmostEqual(result["determinant"], 1., places=10)

    def test_opposite_laboratory_pairs_separate_offset_rotation_and_gain(self):
        # Every pair uses the actual count in native_pairs, including the clipping example.
        def linear_transport(state, plan, phase, incident):
            self.assertFalse(incident)
            self.assertTrue(np.all(phase[:, 5] == 300000.))
            xy = (3.*phase[:, ::2][:, :2] + .05*phase[:, 1:4:2]) @ np.array([[0., 1.], [-1., 0.]])
            xy += np.array([1.e-4, 2.e-4])
            n = len(phase)
            labels = np.full(n, "camera")
            labels[-1] = "wall"
            return (None, np.zeros(n, bool), np.full(n, 2.), labels, np.array([1., 2.]),
                    np.array([xy[:, 0], xy[:, 0]]), np.array([xy[:, 1], xy[:, 1]]))

        state = SimpleNamespace(camera=SimpleNamespace(inserted=True, key="camera", z_mm=2.),
                                sample=SimpleNamespace(z_mm=1.), beam_voltage_kv=300.)
        with patch("temsim.input_io.input_scope"), patch("temsim.calculation_manifest.solver_source_snapshot"), \
                patch("temsim.physics.instrument_magnetic.active_column_events", return_value=()), \
                patch("temsim.editor_batch_job._plan"), \
                patch("temsim.editor_batch_job._transport", side_effect=linear_transport):
            rows = optics.native_pairs(state)["projection_trials"]
        self.assertAlmostEqual(rows[0]["position_gain"], 3.)
        self.assertAlmostEqual(rows[0]["rotation_deg"], 90.)
        self.assertAlmostEqual(rows[-2]["angular_gain_mm"], 50.)
        self.assertEqual(rows[-1]["camera_hits"], 3)
        self.assertNotIn("angular_gain_mm", rows[-1])


class ProjectionLimits(unittest.TestCase):
    def test_signed_field_enclosures_cover_continuous_loop_extrema(self):
        reg = SimpleNamespace(origin_array_m=np.zeros(3), rotation_array=np.eye(3))
        pack = SimpleNamespace(registration=reg, _loops=[(.02, .012, 40.)])
        current = {"winding_current_definition": {"current_a": 2.}}
        owner = SimpleNamespace(coils=[pack], provenance=current)
        edges = np.array([-15., 8., 14., 20.])
        lower, upper = bounds.rate_enclosure({"lens": owner}, edges, 300., ["lens"])
        for i in range(len(edges)-1):
            z = np.linspace(edges[i], edges[i+1], 101)*.001
            value = bounds.larmor_factor(300.)*mu_0*10.*.02**2/(.02**2+(z-.012)**2)**1.5
            self.assertTrue(np.all(lower[i, 1] <= value))
            self.assertTrue(np.all(upper[i, 1] >= value))

    def test_comparison_excludes_last_slab_and_bounds_transfer(self):
        widths = np.full(100, .1)
        self.assertEqual(bounds._crossings(np.full(100, np.pi/2.), widths), 4)
        self.assertGreaterEqual(bounds._crossings(np.full(100, np.pi*.55), widths), 5)
        scales = np.geomspace(.001, 2., 40)
        rng = np.random.default_rng(5)
        for _ in range(20):
            rates = rng.uniform(.1, 1., len(widths))
            lo, hi = .9*rates, 1.2*rates
            matrix = np.eye(2)
            for k, dz in zip(rates, widths):
                c, s = np.cos(k*dz), np.sin(k*dz)
                matrix = np.array([[c, s/k], [-k*s, c]]) @ matrix
            gain = bounds._log_gain(lo, hi, widths, scales, np.diff(np.log(scales)), np.inf)
            self.assertLessEqual(abs(matrix[0, 0]), np.exp(gain))