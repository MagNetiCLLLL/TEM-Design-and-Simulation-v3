"""The object-plane angle check belongs only to Microprobe diffraction."""

from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.gui.result_readout import ResultReadout, result_readout
from temsim.optics.mode_checks import diffraction_angle_metrics, microprobe_angle_status


class AngleStatusTests(TestCase):
    def test_reference_is_informational_and_bad_values_are_unresolved(self):
        for value in (0, .1, np.nextafter(.5, 0), .5, np.nextafter(.5, 1), 30):
            self.assertEqual(microprobe_angle_status(value), "MEASURED")
        for value in (None, -1, True, False, np.bool_(True), "0.1", float("nan"), np.inf):
            self.assertEqual(microprobe_angle_status(value), "UNRESOLVED")

    def test_precomputed_edge_reuses_the_same_incident_population(self):
        from temsim.physics.optical_tuning import tuning_metrics

        state = NS(illumination_mode="TEM", projector_mode="diffraction",
                   sample=NS(inserted=False, specimen_mode="vacuum"))
        slopes = np.tile([-.0006, .0006], 10)[None, :]
        zeros = np.zeros_like(slopes)
        incident = NS(x=zeros, y=zeros, tx=slopes, ty=zeros, z=np.array([1.]),
                      blocked_z=np.full(20, np.nan), alive=np.ones(20, dtype=bool), ray_weight=np.ones(20))
        with patch("temsim.optics.mode_checks._maximum_angle_mrad", side_effect=AssertionError("duplicate pass")):
            measured = tuning_metrics(state, incident, diffraction_current_pa=1.)
        self.assertAlmostEqual(measured["diffraction_alpha_max_mrad"], 1.e3 * np.arctan(.0006))
        # A zero-current support probe is included in the geometric envelope only.
        incident.ray_weight[-2:] = 0.
        slopes[0, -2:] = [-.05, .05]
        support = tuning_metrics(state, incident, diffraction_current_pa=1.)
        self.assertEqual(support["sample_support_probe_survivors"], 2)
        self.assertAlmostEqual(support["diffraction_alpha_max_mrad"], measured["diffraction_alpha_max_mrad"])

    def test_no_angle_qualification_without_a_beam(self):
        state = NS(illumination_mode="TEM", projector_mode="diffraction")
        for current, transmitted in ((0, 100), (None, 10), (1, 0), (1, 1)):
            metrics = diffraction_angle_metrics(state, 0., transmitted=transmitted, current=current)
            self.assertEqual(metrics["diffraction_alpha95_status"], "UNRESOLVED")
            self.assertEqual(metrics["diffraction_alpha_max_status"], "UNRESOLVED")

    def test_percentile_alone_cannot_verify_full_cone(self):
        state = NS(illumination_mode="TEM", projector_mode="diffraction")
        metrics = diffraction_angle_metrics(state, .417, transmitted=100, current=1.)
        self.assertEqual(metrics["diffraction_alpha95_status"], "MEASURED")
        self.assertEqual(metrics["diffraction_alpha_max_status"], "UNRESOLVED")


class CapturedAngleTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    @staticmethod
    def captured(illumination, projector, angle):
        state = NS(illumination_mode=illumination, projector_mode=projector, sample=NS(z_mm=12.))
        support = np.array([[-1., 1.]])
        observation = NS(z_mm=[12.], x_m=support * 1e-6, y_m=support * 0.,
                         tx_rad=support * np.tan(angle * 1e-3), ty_rad=support * 0.)
        incident = NS(ray_weight=np.ones(2), alive=np.ones(2, dtype=bool))
        return NS(state_snapshot=state, signatures={},
                  simulation=NS(incident_checkpoints=observation, incident=incident, metrics={}))

    @patch("temsim.physics.beam_current.effective_source_current_a", return_value=1e-9)
    def test_readout_checks_only_the_selected_illumination_and_projection(self, _current):
        widget = ResultReadout()
        self.addCleanup(widget.close)
        broad = self.captured("TEM", "diffraction", .4)
        widget.publish(broad, "High accuracy")
        self.assertIn("sampled maximum 0.4 mrad", widget.label.text())
        self.assertIn("reference 0.5 mrad", widget.label.text())
        self.assertIn("Check spots separately", widget.label.text())
        narrow = self.captured("TEM", "diffraction", .8)
        widget.publish(narrow, "Preview")
        self.assertNotIn("FAIL", widget.label.text())
        self.assertIn("reference 0.5 mrad", widget.label.text())
        for illumination, projection in (("TEM", "image"), ("STEM", "image"), ("STEM", "diffraction")):
            widget.publish(self.captured(illumination, projection, 30.), "Preview")
            self.assertNotIn("TEM diffraction angle", widget.label.text())
        widget.selection.setCurrentIndex(widget.selection.findData("high"))
        self.assertIn("sampled maximum 0.4 mrad", widget.label.text())
        self.assertIn("reference 0.5 mrad", widget.label.text())

    @patch("temsim.physics.beam_current.effective_source_current_a", return_value=1e-9)
    def test_small_current_halo_remains_visible_without_qualifying_the_beam(self, _current):
        result = self.captured("TEM", "diffraction", .417)
        sim = result.simulation
        p, beam = sim.incident_checkpoints, sim.incident
        # Tilt the complete beam by 3 mrad to test angles relative to the mean direction.
        angles = np.array([[-.417, .417, -.571, .571, -1., 1., -2., 2.]])
        p.tx_rad = beam.tx = np.tan((3. + angles) * 1e-3)
        p.ty_rad = beam.ty = p.x_m = beam.x = p.y_m = beam.y = np.zeros_like(angles)
        beam.alive = np.repeat([True, True, True, False], 2)
        beam.ray_weight = np.repeat([.48, .02, 0., .5], 2)
        readout = result_readout(result, "High accuracy")
        backend = diffraction_angle_metrics(result.state_snapshot, .417, transmitted=4, current=1., incident=beam)
        for row in (readout, backend):
            self.assertEqual(row["diffraction_alpha95_status"], "MEASURED")
            self.assertEqual(row["diffraction_alpha_max_status"], "MEASURED")
            self.assertAlmostEqual(row["diffraction_alpha_max_mrad"], .571)
        widget = ResultReadout()
        self.addCleanup(widget.close)
        widget.publish(result, "High accuracy")
        self.assertNotIn("FAIL", widget.label.text())
        self.assertIn("reference 0.5 mrad", widget.label.text())
        self.assertIn("sampled maximum 0.571", widget.label.text())
        self.assertIn("alpha95 0.417", widget.label.text())

    @patch("temsim.physics.beam_current.effective_source_current_a", return_value=1e-9)
    def test_missing_or_insufficient_checkpoint_remains_unresolved(self, _current):
        result = self.captured("TEM", "diffraction", .1)
        result.simulation.metrics["sample_statistics_status"] = "INSUFFICIENT_EFFECTIVE_RAYS"
        self.assertEqual(result_readout(result, "Preview")["diffraction_alpha95_status"], "UNRESOLVED")
        result.simulation.metrics.clear()
        result.simulation.incident_checkpoints = None
        self.assertEqual(result_readout(result, "Preview")["diffraction_alpha95_status"], "UNRESOLVED")
