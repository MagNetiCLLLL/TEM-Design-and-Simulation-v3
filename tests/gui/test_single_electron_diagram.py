"""Single-electron overlays and camera controls in the ray diagram."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from temsim.gui.single_electron_rays import SingleElectronRays


class SingleElectronDiagramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.page = SingleElectronRays()
        self.addCleanup(self.page.close)
        self.page.resize(1250, 700)
        self.page.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.page.show()
        self.app.processEvents()
        self.view = self.page.plot.getViewBox()
        self.trace = SimpleNamespace(
            z_mm=np.array([0., 450., 765., 1599., 2600., 3300.]),
            x_mm=np.array([0., .02, -.01, .001, -.03, .15]),
            y_mm=np.array([0., -.04, -.01, .001, .01, -.18]),
            metadata={"outcome": "detected", "component": "camera",
                      "landmarks": [["Tip", 0.], ["Gun exit", 450.], ["condenser_aperture_2", 765.],
                                    ["Specimen", 1599.], ["P1", 2600.], ["camera", 3300.]]},
        )

    def test_rotation_keeps_both_zoom_ranges_and_raw_mm_coordinates(self):
        self.page.emission.result_changed.emit(self.trace)
        self.view.setRange(xRange=(700., 800.), yRange=(-.02, .02), padding=0.)
        saved = self.view.viewRange()
        self.page.projection_controls.yz.click()
        self.app.processEvents()
        self.assertEqual(self.view.viewRange(), saved)
        z, y = self.page.trajectory.getData()
        np.testing.assert_array_equal(z, self.trace.z_mm)
        np.testing.assert_allclose(y, self.trace.y_mm)
        self.page.fit.click()
        self.assertGreater(self.view.viewRange()[0][1], 3300.)
        self.assertLess(self.view.viewRange()[1][0], -.18)

    def test_stopped_ray_has_no_downstream_extension_and_clears_on_invalidation(self):
        trace = self.trace
        trace.metadata.update(component="condenser_aperture_2", outcome="intercepted")
        trace.z_mm, trace.x_mm, trace.y_mm = trace.z_mm[:3], trace.x_mm[:3], trace.y_mm[:3]
        self.page.emission.result_changed.emit(trace)
        planes = {line.label.format: line for line in self.page._planes}
        self.assertEqual(planes["C2 Aperture"].pen.style(), Qt.PenStyle.DashLine)
        self.assertEqual(planes["Camera"].value(), 3300.)
        self.assertGreater(self.view.viewRange()[0][1], 3300.)
        np.testing.assert_array_equal(self.page.trajectory.getData()[0], trace.z_mm)
        np.testing.assert_array_equal(self.page.endpoint.getData()[0], [765.])
        self.assertIn("C2 Aperture", self.page.status.text())
        self.page.emission.result_changed.emit(None)
        for line in planes.values():
            self.assertNotIn(line, self.page.plot.plotItem.items)
        for item in (self.page.origin, self.page.endpoint, self.page.trajectory):
            self.assertIsNone(item.getData()[0])
        self.assertNotIn("C2 Aperture", self.page.status.text())
        self.assertFalse(self.page.fit.isEnabled())

    def test_axial_legacy_trace_replaces_landmarks_and_has_finite_extents(self):
        self.page.display_trace(self.trace)
        self.trace.metadata = {"component": "sample", "outcome": "reached_specimen"}
        self.trace.z_mm = self.trace.z_mm[:4]
        self.trace.x_mm = self.trace.y_mm = np.zeros(4)
        self.page.display_trace(self.trace)
        self.assertFalse(self.page._planes)
        (left, right), (bottom, top) = self.view.viewRange()
        self.assertLess(left, 0.)
        self.assertTrue(1599. < right < 3300.)
        self.assertTrue(bottom < 0. < top)
