"""Round-trip an edited column through all three real workbench selectors."""

from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from temsim.gui.joint_fem_page import JointFEMPage
from temsim.gui.main_window import MainWindow


class MethodSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def test_method_settings_and_receiver_are_independent(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        settings = QSettings(str(tmp / "main.ini"), QSettings.IniFormat)
        self.enterContext(patch("temsim.gui.main_window.QSettings", return_value=settings))
        self.enterContext(patch("temsim.gui.result_files.application_result_library_root", return_value=tmp))
        self.enterContext(patch.dict("os.environ", {"LOCALAPPDATA": str(tmp)}))
        self.enterContext(patch.object(MainWindow, "run_preview"))
        self.enterContext(patch.object(JointFEMPage, "start", autospec=True))
        error = self.enterContext(patch.object(MainWindow, "_show_error"))
        w = MainWindow()
        self.addCleanup(w.close)
        w.show()
        self.app.processEvents()
        assembly, thin = w.assembly, w.state
        thin.condenser_aperture_2.radius_mm = .037
        menu = w.assembly_panel.thin_receiver
        self.assertFalse(menu.isHidden())
        actions = {a.data(): a for a in menu.menu().actions()}
        self.assertEqual(len(actions), 5)
        actions["camera_imaging"].trigger()
        self.assertTrue(thin.camera.inserted)
        self.assertEqual(w.assembly_panel.projector_mode.currentData(), "imaging")
        actions["stem_diffraction"].trigger()
        self.assertFalse(thin.camera.inserted)
        self.assertTrue(all(d.inserted for d in thin.stem_detectors))
        self.assertEqual(thin.condenser_aperture_2.radius_mm, .037)
        thin.electron_gun.emitter.ray_count = 3200
        thin.electron_gun.electrostatic_lens.voltage_kv = .16
        thin.step_mm = .09
        thin.camera.inserted = True
        thin.projector_mode = "image"
        thin.nanoprobe_range = "large_angle"
        thin.lenses[0].enabled = False
        w.set_simulation_mode("coil")
        error.assert_not_called()
        coil = w.state
        self.assertTrue(menu.isHidden())
        self.assertEqual(w.assembly, assembly)
        self.assertIsNot(coil, thin)
        self.assertIsNot(coil.electron_gun, thin.electron_gun)
        self.assertEqual(w.workspace.illumination_bar.method.currentData(), "coil")
        self.assertAlmostEqual(coil.condenser_aperture_2.radius_mm, .05)
        self.assertNotEqual(coil.electron_gun.emitter.ray_count, 3200)
        self.assertNotEqual(coil.electron_gun.electrostatic_lens.voltage_kv, .16)
        self.assertEqual(coil.nanoprobe_range, "normal")
        self.assertEqual(coil.projector_mode, "diffraction")
        self.assertFalse(coil.camera.inserted)
        self.assertTrue(coil.lenses[0].enabled)
        self.assertEqual(coil.step_mm, .05)
        self.assertFalse(coil.thin_lens_planes)
        coil.condenser_aperture_2.radius_mm = .043
        coil.electron_gun.emitter.ray_count = 3800
        coil.electron_gun.electrostatic_lens.voltage_kv = .23
        w.set_simulation_mode("hard_edge_lens_fem")
        self.assertTrue(w.assembly_panel.setup_scroll_area.isHidden())
        self.assertTrue(w.parameter_panel.isHidden())
        self.assertTrue(w.assembly_panel.component_pages.isTabVisible(1))
        self.assertTrue(w.assembly_panel.component_pages.isTabVisible(w.assembly_panel.assembly_tree_index))
        self.assertFalse(w.assembly_panel.component_pages.isTabVisible(0))
        self.assertEqual(w.fem_page.projector.mode.currentData(), ("diffraction", "flu_screen"))
        w.fem_page.projector.scale.setValue(85.)
        w.set_simulation_mode("thin")
        error.assert_not_called()
        self.assertIs(w.state, thin)
        self.assertTrue(w.state.camera.inserted)
        self.assertEqual(w.state.step_mm, .09)
        self.assertEqual(w.state.projector_mode, "image")
        self.assertEqual(w.state.nanoprobe_range, "large_angle")
        self.assertEqual(w.state.condenser_aperture_2.radius_mm, .037)
        self.assertEqual(w.state.electron_gun.emitter.ray_count, 3200)
        self.assertEqual(w.state.electron_gun.electrostatic_lens.voltage_kv, .16)
        self.assertFalse(w.state.lenses[0].enabled)
        self.assertFalse(w.assembly_panel.setup_scroll_area.isHidden())
        self.assertFalse(w.parameter_panel.isHidden())
        w.set_simulation_mode("coil")
        self.assertIs(w.state, coil)
        self.assertEqual(w.state.condenser_aperture_2.radius_mm, .043)
        self.assertEqual(w.state.electron_gun.emitter.ray_count, 3800)
        self.assertEqual(w.state.electron_gun.electrostatic_lens.voltage_kv, .23)
        # An edit to the same mechanical modules invalidates the cached
        # geometry. It must not replace the thin controls with coil values.
        thin._resolved_assembly = replace(assembly, exit_z_mm=assembly.exit_z_mm + 1.)
        w.set_simulation_mode("thin")
        error.assert_not_called()
        self.assertEqual(w.assembly, assembly)
        self.assertIsNot(w.state, thin)
        self.assertEqual(w.state.condenser_aperture_2.radius_mm, .037)
        self.assertEqual(w.state.electron_gun.emitter.ray_count, 3200)
        self.assertEqual(w.state.electron_gun.electrostatic_lens.voltage_kv, .16)
        w.set_simulation_mode("hard_edge_lens_fem")
        self.assertEqual(w.fem_page.projector.scale.value(), 85.)
        self.assertEqual(w.assembly, assembly)
        error.assert_not_called()
