"""Small UI-to-calculation binding checks. No transport, wave solve or file capture."""
from dataclasses import asdict
import json
import os
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock, patch

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.gui.mixed_stem_adapter import ELEMENTARY_CHARGE_C, adapt_mixed_stem
from temsim.gui.receiver_imaging import ReceiverImagingView
from temsim.gui.sample_panel import SamplePage
from temsim.gui.sampling_panel import SamplingPanel
from temsim.gui.scan_panel import ScanControlView
from temsim.mixed_stem_workflow import specimen_scan_positions
from temsim.physics.fourdstem import integrate_virtual_detectors
from temsim.physics.mixed_stem_scan import MixedStemScanRequest


class SpecimenBindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def widget(self, cls):
        view = cls()
        self.addCleanup(view.deleteLater)
        return view

    def test_sampling_factors_and_checkpoint_units(self):
        view = self.widget(SamplingPanel)
        view._checkpoint = NS(digest="test")
        view.axis.setCurrentIndex(view.axis.findData("directions"))
        view.budget.setValue(3200)
        for key, n in (("spatial", 11), ("directions", 5), ("energies", 7)):
            view.factors[key].setValue(n)
        view.topology.setChecked(True)
        view.bracket_spacing.setValue(.125)
        view.checkpoint_budget.setValue(16)
        with patch.object(view.pool, "start") as start:
            view.start()
        request = start.call_args.args[0].request
        self.assertEqual((request.axis, request.maximum_rays), ("directions", 3200))
        self.assertEqual((request.spatial_samples, request.direction_samples, request.energy_samples),
                         (11, 5, 7))
        self.assertTrue(request.check_topology)
        self.assertEqual((request.checkpoint_spacing_mm, request.maximum_checkpoint_bytes),
                         (.125, 16 * 1024**2))
        view.reference.setToolTip("old reference")
        view.set_checkpoint(None)
        self.assertEqual(view.reference.toolTip(), "")

    def test_sample_geometry_bandwidth_and_thermal_input(self):
        view = self.widget(SamplePage)
        sample = NS(envelope_shape="disk", wave_frozen_phonon_sigma_by_element_angstrom={"Si": .05})
        view._state = NS(sample=sample)
        view._changed = Mock()
        view.scalar_controls["size_x_nm"].setValue(4.25)
        self.assertEqual((sample.size_x_nm, sample.size_y_nm), (4.25, 4.25))
        bandwidth = view.wave_scalar_controls["wave_bandwidth_fraction"]
        bandwidth.setValue(.4)
        bandwidth.setValue(0.)
        self.assertEqual(sample.wave_bandwidth_fraction, 1e-6)
        errors = []
        view.error.connect(errors.append)
        for text in ('{"Si": -1}', '{"Si": true}', '{'):
            view.element_sigma.setText(text)
            view.element_sigma.editingFinished.emit()
            self.assertEqual(json.loads(view.element_sigma.text()), {"Si": .05})
            self.assertEqual(sample.wave_frozen_phonon_sigma_by_element_angstrom, {"Si": .05})
        self.assertEqual(len(errors), 3)
        view.element_sigma.setText('{"Si": 0.075}')
        view.element_sigma.editingFinished.emit()
        self.assertEqual(sample.wave_frozen_phonon_sigma_by_element_angstrom, {"Si": .075})

    def test_mixed_rectangular_raster_dose_and_seed(self):
        ac = NS(scan_pixels_x=3, scan_lines=2, scan_pixel_size_nm=.25, scan_frame_period_s=.006)
        sample = NS(scan_origin_x_nm=2., scan_origin_y_nm=-1., stem_poisson_enabled=True,
                    stem_poisson_seed=731)
        state = NS(ac_deflector=ac, sample=sample)
        positions = specimen_scan_positions(state)
        request = MixedStemScanRequest(pixels=3, pitch_nm=.25)
        checkpoint = NS(reference_current_a=2e-12, digest="source", beam=NS(total_weight=.8),
                        record=dict(original_positive_count=1000))
        fractions = dict(bf=np.full((2, 3), .2), adf=np.full((2, 3), .1))
        scan = NS(scan_x_nm=positions[..., 0], scan_y_nm=positions[..., 1], source_checkpoint=checkpoint,
                  record=dict(request=asdict(request)), fractions=fractions,
                  current_a={k: v * checkpoint.reference_current_a for k, v in fractions.items()})
        frame, _ = adapt_mixed_stem(NS(state_snapshot=state, scan=scan))
        np.testing.assert_allclose(frame.scan_x_um[0], np.array([1.75, 2., 2.25]) * 1e-3)
        np.testing.assert_allclose(frame.scan_y_um[:, 0], np.array([-1.125, -.875]) * 1e-3)
        self.assertEqual(frame.dwell_time_s, .001)
        self.assertEqual(frame.metrics["ideal_exit_angle_detectors_mrad"]["haadf"], [50., 150.])
        np.testing.assert_allclose(frame.expected_electrons["bf"], .2 * 2e-12 * .001 / ELEMENTARY_CHARGE_C)
        rng = np.random.default_rng(sample.stem_poisson_seed)
        for key in ("bf", "haadf"):
            np.testing.assert_array_equal(frame.poisson_counts[key], rng.poisson(frame.expected_electrons[key]))

    def test_virtual_response_uses_owning_frame_and_active_pixel_settings(self):
        view = self.widget(ScanControlView)
        sample = NS()
        view._state = NS(sample=sample)
        raw = np.full((1, 1, 2, 2), .125)
        metadata = dict(provenance=dict(stored_frame_quantity="configuration-averaged diffraction probability"))
        artifact = NS(path=None, metadata=metadata, data=raw)
        view._stem_frame = NS(fourdstem_artifact=artifact,
                              metrics=dict(source_electrons_per_pixel=120., incident_sample_fraction=.25))
        view._update_fourdstem_summary(view._stem_frame)
        self.assertIn("In memory", view.fourdstem_summary.text())
        self.assertFalse(view.fourdstem_enabled.isChecked())
        self.assertTrue(view.fourdstem_response_mode.isEnabled())
        view.fourdstem_response_mode.setCurrentIndex(view.fourdstem_response_mode.findData("adjustable"))
        gain = view.fourdstem_response_controls["gain_counts_per_electron"]
        gain.setValue(0.)
        self.assertEqual(sample.stem_fourdstem_gain_counts_per_electron, 1e-9)
        gain.setValue(2.)
        view.fourdstem_response_controls["quantum_efficiency"].setValue(.5)
        response, dose, units = view._fourdstem_virtual_response(artifact)
        self.assertEqual((dose, units), (30., "detector counts"))
        detector = NS(key="all", weights=np.ones((2, 2)))
        data = integrate_virtual_detectors(raw, [detector], response=response, electrons_per_frame=dose)
        self.assertAlmostEqual(data["all"][0, 0], raw.sum() * 30. * .5 * 2.)
        other = NS(path=None, metadata=metadata, data=raw)
        with self.assertRaisesRegex(ValueError, "exposure"):
            view._fourdstem_virtual_response(other)
        gain.setValue(1.)
        response, dose, units = view._fourdstem_virtual_response(other)
        self.assertEqual((response.quantum_efficiency, dose, units), (.5, 1., "response-weighted probability"))

    def test_receiver_preview_uses_selected_blur_and_contrast(self):
        view = self.widget(ReceiverImagingView)
        view.receiver.addItem("Camera", "camera")
        view.mode.setCurrentIndex(view.mode.findData("position"))
        view._result = NS(state_snapshot=NS())
        view._fit_next = False
        view._draw_trajectory = view._draw_sensor_outline = Mock()
        view._update_playback_controls = Mock()
        ideal = np.array([[.4, 0.], [0., 0.]])
        blur = np.full((2, 2), .1)
        image = NS(name="Test", ideal_probability=ideal, response_probability=blur,
                   x_mm=np.arange(2), y_mm=np.arange(2), metrics={})
        preview = NS(image=image, status="GEOMETRIC_PREVIEW", detail="test")
        prepared = NS(preview=Mock(return_value=preview), base_image=image)
        view._prepared_scan = Mock(return_value=prepared)
        for checked, expected in ((True, blur), (False, ideal)):
            view.detector_blur.setChecked(checked)
            view._render()
            self.assertTrue(view.detector_blur.isEnabled())
            self.assertFalse(view.exposure.isEnabled())
            np.testing.assert_array_equal(view.image.image, expected)
        self.assertEqual(prepared.preview.call_count, 1)
