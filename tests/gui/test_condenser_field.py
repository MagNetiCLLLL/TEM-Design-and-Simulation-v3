"""The section tab must follow the completed illumination, including retries."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QThreadPool
from PySide6.QtWidgets import QApplication

from temsim.fem.illumination import read_lenses, set_lenses
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.normal_default import DUAL_GAP, configured_currents
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.relay import reference
from temsim.fem.split_condenser import SplitCondenser
from temsim.gui.main_window import MainWindow
from temsim.gui.pole_piece_field import PolePieceFieldPage


class CondenserFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        profile = load_profile(default_fem_profile())
        currents = configured_currents(profile)
        cls.old = dict(geometry="installed", split=None, field_sha256="test-reference",
                       reference=reference(profile), lenses_A=read_lenses(currents), current_A=currents)
        currents = set_lenses(currents, {"C1": -3., "C2": 2.})
        split = SplitCondenser(profile, load_bore_table(profile, "column"), pitch_mm=2.)
        cls.new = dict(cls.old, geometry=DUAL_GAP, split=split.summary(), field_sha256="test-dual",
                       lenses_A=read_lenses(currents), current_A=currents)

    def setUp(self):
        self.page = PolePieceFieldPage()
        self.addCleanup(self.page.close)
        self.page.set_fem_profile(default_fem_profile())

    def _complete(self):
        self.assertTrue(QThreadPool.globalInstance().waitForDone(30000))
        self.app.processEvents()
        self.assertIsNone(self.page._loading)

    def test_switch_and_unit_fields_follow_fresh_trace(self):
        page = self.page
        page.set_illumination_trial(self.new)
        page.show()
        self._complete()
        self.assertIn("Dual-gap", page.status.text())
        self.assertTrue(page.axis_plot.isVisible())
        self.assertIn("Radial return plate", page._section.names)
        pair = page._section.fields
        one, two = (page._views[key].fields for key in ("c1", "c2"))
        for field in ("Bx", "Bz"):
            np.testing.assert_allclose(pair[field], -3.*one[field] + 2.*two[field])
        np.testing.assert_allclose(pair["Bx"], -pair["Bx"][::-1])
        np.testing.assert_allclose(pair["Bz"], pair["Bz"][::-1])
        for key, target in (("c1", 500.), ("c2", 650.)):
            page.source.setCurrentIndex(page.source.findData(key))
            self.assertIsNone(page._loading)
            section = page._section
            hz = section.fields["Bz"][len(section.x)//2]
            self.assertAlmostEqual(section.z[np.argmax(abs(hz))], target, delta=1.)
        with patch("temsim.gui.pole_piece_field.DUAL_PITCH_MM", 2.):
            page.set_illumination_trial(self.old)
            self.assertIsNone(page._section)
            self._complete()
        self.assertIn("tecnai\u6781\u9774", page.status.text())
        self.assertNotIn("Radial return plate", page._section.names)
        for key in ("c1", "c2"):
            section = page._views[key]
            hz = section.fields["Bz"][len(section.x)//2]
            self.assertAlmostEqual(section.z[np.argmax(abs(hz))], 550., delta=1.)
        self.assertEqual(page.source.currentData(), "pair")
        self.assertNotEqual(page.source.findData("reference"), -1)

    def test_changed_basis_does_not_fall_back_to_reference(self):
        corrupt = dict(self.new, split=dict(self.new["split"], basis_sha256=["a"*64, "b"*64]))
        self.page.set_illumination_trial(corrupt)
        self.page.show()
        self._complete()
        self.assertIsNone(self.page._section)
        self.assertIn("basis differs", self.page.status.text())

    def test_single_electron_path_is_clipped_to_the_matching_combined_field(self):
        page = self.page
        page.set_illumination_trial(self.new)
        page.show()
        self._complete()
        result = SimpleNamespace(metadata={"field_sha256": self.new["field_sha256"]},
                                 z_mm=np.array([0., 500., 620., 650., 1599.2]), x_mm=np.arange(5)*1.e-5)
        page.set_trajectory(result)
        page.set_single_electron_mode(True)
        self.assertEqual(page.source.currentData(), "pair")
        np.testing.assert_array_equal(page.trajectory.getData()[0], [500., 620., 650.])
        self.assertTrue(page.trajectory_fit.isEnabled())
        page.source.setCurrentIndex(page.source.findData("c2"))
        self.assertIsNone(page.trajectory.getData()[0])
        self.assertFalse(page.single_electron_button.isChecked())
        page.set_single_electron_mode(True)
        self.assertEqual(page.source.currentData(), "pair")
        result.metadata["field_sha256"] = "different-trial"
        page.set_trajectory(result)
        self.assertFalse(page.trajectory_fit.isEnabled())
        self.assertIsNone(page.trajectory.getData()[0])
        self.assertIn("different magnetic field", page.trajectory_key.text())

    def test_superseded_view_cannot_reappear_after_switch(self):
        from pathlib import Path
        workspace = Mock()
        workspace.magnetic_field.fem_field = self.page
        fem = SimpleNamespace(illumination_mode="nano_probe", trial_directory=Path("current"),
                              result={"illumination": self.new})
        window = SimpleNamespace(_material_fields_active=True, fem_page=fem, state=None, workspace=workspace)
        MainWindow._sync_illumination(window)
        self.assertEqual(self.page._plan, self.new)
        self.page._loading = stale = object()
        fem.result, fem.trial_directory = None, None
        MainWindow._sync_illumination(window)
        self.page._loaded(stale, {"pair": object()}, "")
        self.assertEqual(self.page._views, {})
        self.assertEqual(self.page.source.currentData(), "reference")
        self.assertIsNone(self.page._plan)


if __name__ == "__main__":
    unittest.main()
