"""The initial FEM view, retrace and downstream tools must describe the same population."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtCore import QProcess, QThreadPool
from PySide6.QtWidgets import QApplication, QLabel

from temsim.fem import normal_default
from temsim.fem.profiles import default_c1_fem_profile, default_fem_profile
from temsim.gui.fem_excitation_dialog import FEMExcitationDialog
from temsim.gui.fem_si110 import Si110Dialog
from temsim.gui.fem_tem_camera import TEMCameraDialog
from temsim.gui.illumination_controls import FEMIlluminationDialog
from temsim.gui.joint_fem_page import JointFEMPage
from temsim.gui.main_window import MainWindow


class FEMDefaultTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.page = JointFEMPage()
        self.addCleanup(self.page.close)
        self.addCleanup(self.page.shutdown)
        self.page.projector.mode.setCurrentIndex(3)  # Illumination only, no external worker.
        self.workspace = Mock()
        window = SimpleNamespace(_material_fields_active=True, state=None,
                                 fem_page=self.page, workspace=self.workspace)
        self.page.illumination_changed.connect(lambda: MainWindow._sync_illumination(window))
        self.preview = normal_default.preview_dir()
        self.proposal = self.workspace.single_electron_rays.emission.set_illumination_trial

    def finish_load(self):
        self.assertTrue(QThreadPool.globalInstance().waitForDone(10000))
        self.app.processEvents()
        self.assertIsNone(self.page._load_token)

    def test_preview_binds_the_measured_population_and_retraces_the_same_options(self):
        page = self.page
        page.start()
        self.finish_load()
        self.assertEqual(page.trial_directory, self.preview, page.status.text())
        self.assertEqual(page.projector.inputs[-1], self.preview)
        self.proposal.assert_called_with(self.preview / "proposal.json")
        for item in ("Default preview", "Normal sixfold", "100 µm C2", "angular_quadrature", "seed 1249",
                     "4,096 emitted", "3,596 at gun exit", "1,422 through C2", "1,422 at specimen",
                     "143.635 pA weighted", "4 crossovers"):
            self.assertIn(item, page.status.text())
        self.assertFalse(page.view_probe.isEnabled())
        self.assertTrue(page.fit.isEnabled())
        with patch("temsim.gui.projector_controls.QProcess.start") as launch:
            page.projector.mode.setCurrentIndex(0)
            args = launch.call_args.args[1]
            self.assertEqual(args[args.index("--incident")+1], str(self.preview))
            self.assertNotIn("--reference", args)
            page.projector.mode.setCurrentIndex(3)
        scan = Si110Dialog(page.total_field_manifest, page.profile, page.trial_directory)
        self.addCleanup(scan.close)
        self.assertEqual(scan.arguments(), ["--illumination", str(self.preview)])
        with patch.object(TEMCameraDialog, "exec", return_value=False), \
                patch("temsim.gui.fem_tem_camera._microprobe", return_value=None) as compatible:
            page.tem_camera.click()
            compatible.assert_any_call(self.preview, page.profile)
        with patch.object(page.process, "start") as launch:
            page.retrace.click()
            args = launch.call_args.args[1]
            self.assertTrue(args[1].endswith("illumination.py"))
            self.assertEqual(args[3:], ["--profile", str(default_fem_profile()), *normal_default.options()])
            self.assertNotEqual(page._trial[0], self.preview)
            with patch.object(normal_default, "verify", side_effect=ValueError("wrong current")) as verify:
                page._finished(0, QProcess.NormalExit)
            verify.assert_called_once()
            self.assertIn("wrong current", page.status.text())
            self.assertEqual(page.trial_directory, self.preview)

    def test_legacy_replay_cannot_override_the_default_and_invalid_preview_fails_closed(self):
        page = self.page
        page.working_point.setCurrentIndex(page.working_point.findData(str(default_fem_profile())))
        self.finish_load()
        self.assertEqual(page.result["emitted"], 100000)
        self.assertIsNone(page.trial_directory)
        self.proposal.assert_called_with(None)
        with patch.object(page.process, "start") as launch:
            page.retrace.click()
            args = launch.call_args.args[1]
            self.assertTrue(args[0].endswith("replay.py"))
            self.assertIn("--legacy-reference", args)
            page._finished(1, QProcess.CrashExit)
        page._replays[default_fem_profile()] = self.preview / "unrelated-replay"
        page.restore.click()
        self.finish_load()
        self.assertEqual(page.trial_directory, self.preview)
        with patch.object(normal_default, "verify", side_effect=ValueError("invalid preview")):
            page.start()
            self.finish_load()
        self.assertIn("invalid preview", page.status.text())
        self.assertIsNone(page.result)
        self.assertIsNone(page.trial_directory)
        self.assertIsNone(page.projector.inputs)
        self.assertFalse(page.retrace.isEnabled())
        self.assertFalse(page.si110.isEnabled())
        self.proposal.assert_called_with(None)

    def test_selecting_c1_supersedes_a_pending_default_load(self):
        page = self.page
        page.start()
        page.working_point.setCurrentIndex(page.working_point.findData(str(default_c1_fem_profile())))
        self.finish_load()
        self.assertEqual(page.total_field_manifest, default_c1_fem_profile())
        self.assertIsNone(page.trial_directory)
        self.assertIsNone(page.projector.inputs[-1])
        self.proposal.assert_called_with(None)
        dialog = FEMIlluminationDialog("nano_probe", page.profile, page.total_field_manifest)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.design.currentData(), "installed")
        self.assertNotIn("--relay", dialog.arguments())

    def test_rebuild_starts_with_verified_currents_and_keeps_the_original_profile(self):
        page = self.page
        page.start()
        self.finish_load()
        original = page.profile["current_A"].copy()
        selected = page.result["illumination"]["current_A"]
        self.assertEqual(len(selected), 18)
        with patch.object(FEMExcitationDialog, "exec", return_value=False) as show:
            page.rebuild.click()
            dialog = page.findChild(FEMExcitationDialog)
            self.addCleanup(dialog.close)
            self.assertFalse(dialog.trial_button.isEnabled())
            self.assertTrue(any("Retrace" in label.text() for label in dialog.findChildren(QLabel)))
            dialog.accept()
            self.assertEqual(dialog.settings["current_A"], original | selected)
            self.assertEqual(page.profile["current_A"], original)
            self.assertIsNone(page._rebuild_destination)
            with patch.object(normal_default, "verify", side_effect=ValueError("invalid excitation")):
                page.rebuild.click()
            self.assertEqual(show.call_count, 1)
            self.assertIn("invalid excitation", page.status.text())
