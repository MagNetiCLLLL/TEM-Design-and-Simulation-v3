"""The normal specimen and receiver workspace belongs to the selected column."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from temsim.gui.fem_column_observation import Holder, ReceiverView
from temsim.gui.instrument_tree import TreeSelection
from temsim.gui.joint_fem_page import JointFEMPage
from temsim.gui.main_window import MainWindow


class FEMColumnTabTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.dict("os.environ", {"LOCALAPPDATA": str(tmp)}))
        self.enterContext(patch("temsim.gui.main_window.QSettings",
                                return_value=QSettings(str(tmp/"column.ini"), QSettings.IniFormat)))
        self.enterContext(patch("temsim.gui.result_files.application_result_library_root", return_value=tmp))
        self.enterContext(patch.object(MainWindow, "run_preview"))
        self.enterContext(patch.object(JointFEMPage, "start", autospec=True))
        self.window = MainWindow()
        self.addCleanup(self.window.close)
        self.window.show()
        self.app.processEvents()

    def test_fem_reuses_sample_and_screen_slots_without_reusing_editor_state(self):
        w = self.window
        workspace, tabs = w.workspace, w.workspace.tabs
        sample_index = tabs.indexOf(workspace.sample_page)
        receiver_index = tabs.indexOf(workspace.illuminating_page)
        original = [tabs.widget(i) for i in range(tabs.count())]
        titles = [tabs.tabText(i) for i in range(tabs.count())]
        workspace.illuminating_page.setCurrentIndex(2)
        tabs.setTabToolTip(sample_index, "Editor specimen")
        sample = w.state.sample
        settings = sample.inserted, sample.specimen_mode, sample.thickness_nm
        w.set_simulation_mode("hard_edge_lens_fem")
        fem = w._fem_column_tabs
        for cycle in range(2):
            if cycle:
                w.set_simulation_mode("hard_edge_lens_fem")
            self.assertIs(fem, w._fem_column_tabs)
            self.assertEqual([tabs.tabText(i) for i in range(tabs.count())], titles)
            self.assertTrue(tabs.isTabEnabled(sample_index))
            self.assertTrue(tabs.isTabEnabled(receiver_index))
            self.assertFalse(tabs.isTabEnabled(tabs.indexOf(workspace.scanning_page)))
            self.assertIs(tabs.widget(sample_index), fem.sample)
            self.assertIs(tabs.widget(receiver_index), fem.illuminating)
            self.assertEqual(fem.illuminating.tabText(0), "Camera / screen")
            self.assertEqual(fem.illuminating.count(), 1)
            w._select_component_from_workspace("sample")
            self.assertIs(tabs.currentWidget(), fem.sample)
            self.assertTrue(fem.sample.isVisible())
            self.assertFalse(workspace.sample_page.isVisible())
            control = fem.sample.findChild(Holder)
            self.assertIsNotNone(control)
            self.assertEqual(w.findChildren(Holder), [control])
            self.assertIsNone(fem.illuminating.findChild(Holder))
            self.assertIsNone(w.fem_page.findChild(Holder))
            obs = w.fem_page.column_observation
            self.assertIs(control.state, obs)
            self.assertEqual(control.inserted.isChecked(), bool(cycle))
            control.material.setCurrentIndex(1)
            control.thickness.setValue(5.5)
            control.seed.setValue(100 + cycle)
            self.assertEqual(obs.specimen, dict(specimen="amorphous_carbon", thickness_nm=5.5, seed=100 + cycle))
            # Publish one synthetic worker frame while the Sample page is visible.
            obs.image = np.arange(4).reshape(2, 2)
            obs.record = dict(detector="flu_screen", specimen=obs.specimen, length_mm=50.,
                              z_mm=3314.15, pitch_um=20., psf_yx_mm=None, projection_sha256="projection",
                              frame=dict(stats=dict(counts=dict(detected=6, blocked=0, missed=0, unresolved=0),
                                                    exposure_ms=1000., detected_pA=9.6e-7)))
            obs.changed.emit()
            np.testing.assert_array_equal(fem.sample.findChild(ReceiverView).image.image, obs.image)
            # Tree navigation must never change the selected projector.
            w.assembly_panel.component_activated.emit(TreeSelection("camera", "Camera", None), "assembly")
            self.assertIs(tabs.currentWidget(), fem.sample)
            w.assembly_panel.component_activated.emit(TreeSelection("flu_screen", "Fluorescent Screen", None), "assembly")
            self.assertIs(tabs.currentWidget(), fem.illuminating)
            self.assertEqual(w.fem_page.projector.mode.currentData(), ("diffraction", "flu_screen"))
            self.assertTrue(fem.illuminating.currentWidget().isVisible())
            self.assertFalse(workspace.receiver_imaging.isVisible())
            view = fem.illuminating.findChild(ReceiverView)
            self.assertIs(view.state, w.fem_page.receiver_view.state)
            np.testing.assert_array_equal(view.image.image, obs.image)
            for receiver in (view, w.fem_page.receiver_view):
                self.assertIn("Amorphous carbon", receiver.title.text())
                self.assertIn("5.5 nm", receiver.title.text())
            view.stretch.click()
            self.assertEqual(obs.specimen, dict(specimen="amorphous_carbon", thickness_nm=5.5, seed=100 + cycle))
            fem.show_sample()
            control.inserted.setChecked(False)
            self.assertIsNone(view.image.image)
            self.assertEqual(obs.specimen["specimen"], "vacuum")
            self.assertFalse(control.inserted.isChecked())
            control.inserted.setChecked(True)
            self.assertIs(w.state.sample, sample)
            self.assertEqual((sample.inserted, sample.specimen_mode, sample.thickness_nm), settings)
            w.set_simulation_mode("thin")
            self.assertEqual([tabs.widget(i) for i in range(tabs.count())], original)
            self.assertEqual(workspace.illuminating_page.currentIndex(), 2)
            self.assertEqual(tabs.tabToolTip(sample_index), "Editor specimen")
            self.assertTrue(tabs.isTabEnabled(sample_index))
            self.assertTrue(tabs.isTabEnabled(receiver_index))
            self.assertFalse(fem.sample.isVisible())
            self.assertFalse(fem.illuminating.isVisible())
            self.assertEqual((sample.inserted, sample.specimen_mode, sample.thickness_nm), settings)
