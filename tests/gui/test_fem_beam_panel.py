"""FEM panels read only the paired FEM traces and their verified endpoints."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.fem.ray_paths import FEMRayPaths
from temsim.gui.fem_beam_panel import FEMBeamPanel, _plane


class FEMBeamPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.up = FEMRayPaths(
            np.array([0., 50., 100.]),
            np.array([[[1.e-6, 0.], [.1, .2], [.2, -.3]],
                      [[0., 2.e-6], [.01, .02], [np.nan, np.nan]]]),
            np.array([27, 50]), np.array([3, 1]))
        self.down = FEMRayPaths(np.array([100., 200.]), np.array([[[.2, -.3], [4., 6.]]]),
                                np.array([27]), np.array([4]))
        self.panel = FEMBeamPanel()
        self.addCleanup(self.panel.close)

    def test_no_extrapolation_across_a_stop_or_missing_segment(self):
        ids, xy = _plane(self.up, 50.)
        np.testing.assert_array_equal(ids, [27, 50])
        ids, xy = _plane(self.up, 75.)
        np.testing.assert_array_equal(ids, [27])
        np.testing.assert_allclose(xy, [[.15, -.05]])
        self.assertFalse(len(_plane(self.up, 101.)[0]))
        self.assertFalse(len(_plane(self.down, 99.)[0]))

    def test_angle_preserves_zoom_and_source_identity(self):
        panel = self.panel
        panel.resize(375, 644)
        panel.show()
        panel.set_data(self.up, ({}, self.down), {}, None)
        self.app.processEvents()
        for plot in (panel.source_plot, panel.beam_plot):
            plot.setRange(xRange=(.3, .7), yRange=(.1, .2), padding=0.)
        self.app.processEvents()
        original = [plot.viewRange() for plot in (panel.source_plot, panel.beam_plot)]
        panel.set_angle(65.1)
        self.app.processEvents()
        panel.set_angle(90.)
        self.app.processEvents()
        np.testing.assert_allclose([plot.viewRange() for plot in (panel.source_plot, panel.beam_plot)], original)
        np.testing.assert_allclose(panel.source_points.getData(), [[0., 2.], [-1., 0.]], atol=1.e-12)
        np.testing.assert_allclose(panel.beam_points.getData(), [[-300.], [-200.]])
        np.testing.assert_equal(panel._beam_ids, [27])
        panel.fit_source.click()
        panel.fit_beam.click()
        self.assertNotEqual(panel.source_plot.viewRange(), original[0])
        self.assertNotEqual(panel.beam_plot.viewRange(), original[1])

    def test_z_controls_and_clearing_projection(self):
        panel = self.panel
        positions = []
        panel.z_changed.connect(positions.append)
        panel.set_data(self.up, ({}, self.down), {}, None)
        self.assertEqual(panel.z_spin.value(), 100.)
        panel.tip.click()
        panel.z_spin.setValue(150.)
        np.testing.assert_allclose(panel.beam_points.getData(), [[2.1], [2.85]])
        panel.receiver.click()
        self.assertEqual(positions, [100., 0., 150., 200.])
        panel.set_data(self.up, None, {}, None)
        self.assertFalse(panel.receiver.isEnabled())
        self.assertEqual(positions[-1], 100.)
        self.assertIn("representative", panel.beam_summary.text())
        panel.clear()
        self.assertFalse(panel.isEnabled())
        self.assertFalse(len(panel.beam_points.data))
        self.assertFalse(len(panel.source_points.data))
        self.assertFalse(panel.details.text())

    def test_verified_weighted_positions_and_hit_only_receiver(self):
        panel = self.panel
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            sample = directory / "landings.npz"
            receiver = directory / "paths.npz"
            np.savez(sample, ray_ids=[27, 39], current_uA=[.001, .002],
                     end=[[.0002, -.0003, .1, .1], [.0003, .0006, .2, .2]])
            np.savez(receiver, all_ids=[27, 39], current_uA=[.001, .002],
                     all_hit=[True, False], final_mm=[[4., 6.], [10., 12.]])
            report = dict(landings_sha256=sha256(sample.read_bytes()).hexdigest(), sample=2, sample_nA=3.)
            proj = (dict(path_sha256=sha256(receiver.read_bytes()).hexdigest(),
                         specimen_rays=2, detector_rays=1, detector_pA=1000.), self.down)
            panel.set_data(self.up, proj, report, directory, projection_directory=directory)
            np.testing.assert_allclose(panel.beam_points.getData(), [[200., 300.], [-300., 600.]])
            self.assertIn("3000 pA", panel.beam_summary.text())
            self.assertIn("266.667, 300", panel.details.text())
            panel.receiver.click()
            np.testing.assert_allclose(panel.beam_points.getData(), [[4.], [6.]])
            self.assertIn("1000 pA", panel.beam_summary.text())
            sample.write_bytes(b"another trace")
            receiver.write_bytes(b"another trace")
            panel.set_data(self.up, proj, report, directory, projection_directory=directory)
            self.assertIn("representative", panel.beam_summary.text())
            panel.specimen.click()
            self.assertIn("representative", panel.beam_summary.text())
            np.testing.assert_allclose(panel.beam_points.getData(), [[200.], [-300.]])

    def test_bounded_endpoint_plot_keeps_coloured_source_ids_and_full_statistics(self):
        n = 5000
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "landings.npz"
            end = np.zeros((n, 4))
            end[27, :2] = [.0002, -.0003]
            np.savez(p, ray_ids=np.arange(n), current_uA=np.full(n, .001), end=end)
            report = dict(landings_sha256=sha256(p.read_bytes()).hexdigest(), sample=n, sample_nA=float(n))
            self.panel.set_data(self.up, None, report, tmp)
            self.assertEqual(len(self.panel._beam_ids), 2048)
            self.assertIn(27, self.panel._beam_ids)
            self.assertIn("5,000 arrivals", self.panel.beam_summary.text())
            self.assertIn("5e+06 pA", self.panel.beam_summary.text())
            self.assertIn("0.04, -0.06", self.panel.details.text())

    def test_legacy_column_without_gun_and_zero_hits(self):
        incident = FEMRayPaths(np.array([5., 100.]), self.up.xy_mm[:, 1:], self.up.source_ids, self.up.groups)
        missed = FEMRayPaths(self.down.z_mm, self.down.xy_mm, self.down.source_ids, np.array([5]))
        panel = self.panel
        panel.set_data(incident, ({}, missed), {}, None)
        self.assertFalse(panel.tip.isEnabled())
        self.assertFalse(panel.fit_source.isEnabled())
        panel.receiver.click()
        self.assertFalse(len(panel.beam_points.data))
        self.assertFalse(panel.fit_beam.isEnabled())
