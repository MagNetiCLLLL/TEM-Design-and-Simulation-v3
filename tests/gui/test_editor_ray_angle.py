"""Changing the ray projection must retain the inspected region."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.gui.visualization import VisualizationWorkspace


class EditorRayAngleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def test_image_markers_describe_captured_optics_independently_of_waists(self):
        from temsim.gui.ray_plane_labels import thin_projection_labels
        from temsim.thin_projector import apply_thin_projector
        from tools.validate_thin_normal import thin_normal_state
        state = thin_normal_state(1024)
        label, images = thin_projection_labels(state)
        self.assertEqual(images, ())
        self.assertIn("50 mm", label)
        apply_thin_projector(state, "camera_imaging")
        label, images = thin_projection_labels(state)
        self.assertIn("100,000×", label)
        np.testing.assert_allclose(images, [1686.9, 2049.543241, 2228.522256, 2428.725037],
                                   rtol=0., atol=1e-5)
        state.thin_lens_planes["projector_lens_2"]["field_t"] *= .95
        self.assertNotIn("100,000×", thin_projection_labels(state)[0])

    def test_angle_buttons_and_slider_keep_the_current_view(self):
        workspace = VisualizationWorkspace()
        self.addCleanup(workspace.close)
        workspace.plot.clear()
        curve = workspace.plot.plot()
        box = workspace.plot.getViewBox()
        x = np.array([[-1.], [0.], [1.]])*1.e-3
        branch = SimpleNamespace(z=np.array([0., 650., 1599.2]), x=x, y=x*8.,
                                 tx=x*0., ty=x*0., blocked_z=np.array([np.nan]))
        workspace._ray_bundle_records = [(curve, branch)]
        for mode, model in (("ideal_thin", "gaussian"), ("unified", "copper_coil")):
            with self.subTest(mode=mode):
                state = SimpleNamespace(simulation_mode=mode, round_lens_field_model=model)
                workspace._last_result = SimpleNamespace(
                    state_snapshot=state, workflow="rays",
                    assembly=SimpleNamespace(vacuum_bore_segments=[SimpleNamespace(inner_diameter_mm=20.)]),
                    simulation=SimpleNamespace(incident=branch, branches={}))
                workspace.projection_xz.click()
                workspace._redraw_projection_items()
                # Axis-only zoom can leave the other axis in automatic range mode.
                box.enableAutoRange(y=True)
                box.setXRange(625., 735., padding=0.)
                box.updateAutoRange()
                before = box.viewRange()
                workspace.projection_yz.click()
                box.updateAutoRange()
                self.assertAlmostEqual(np.nanmax(curve.getData()[1]), 8.)
                np.testing.assert_allclose(box.viewRange(), before)

                workspace.auto_zoom.setChecked(True)
                box.setYRange(-.035, .09, padding=0.)
                before = box.viewRange()
                workspace.projection_slider.setValue(651)
                workspace._finalize_projection()
                box.updateAutoRange()
                self.assertAlmostEqual(workspace._projection_angle_deg, 65.1)
                angle = np.deg2rad(65.1)
                self.assertAlmostEqual(np.nanmax(curve.getData()[1]), np.cos(angle) + 8.*np.sin(angle))
                np.testing.assert_allclose(box.viewRange(), before)

                workspace.fit_column.click()
                np.testing.assert_allclose(box.viewRange()[0], [0., 1599.2])
                fitted = box.viewRange()
                workspace.projection_xz.click()
                np.testing.assert_allclose(box.viewRange(), fitted)
