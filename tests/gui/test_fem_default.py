"""The initial FEM view, retrace and downstream tools must describe the same population."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtCore import QProcess, QThreadPool
from PySide6.QtWidgets import QApplication, QLabel

from temsim.fem import normal_default
from temsim.fem.detector_counts import load_scan
from temsim.fem.probe_screen import screen
from temsim.fem.profiles import default_c1_fem_profile, default_fem_profile
from temsim.gui.fem_excitation_dialog import FEMExcitationDialog
from temsim.gui.fem_si110 import Si110Dialog
from temsim.gui.fem_tem_camera import TEMCameraDialog
from temsim.gui.illumination_controls import BeamReport, FEMIlluminationDialog, IlluminationBar, fem_report
from temsim.gui.joint_fem_page import JointFEMPage, _probe_summary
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
        self.workspace.illumination_bar = IlluminationBar()
        self.addCleanup(self.workspace.illumination_bar.close)
        window = SimpleNamespace(_material_fields_active=True, state=None,
                                 fem_page=self.page, workspace=self.workspace)
        self.page.illumination_changed.connect(lambda: MainWindow._sync_illumination(window, reset_mode=True))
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
        self.assertIn("Normal halo", page.working_point.currentText())
        self.assertEqual(page.trial_directory, self.preview, page.status.text())
        self.assertEqual(page.projector.inputs[-1], self.preview)
        self.proposal.assert_called_with(self.preview / "proposal.json")
        result = page.result
        self.assertEqual(result["emitted"], 100_000)
        for item in ("Default preview", "Normal halo", "100 µm C2", "angular_quadrature", "seed 1249",
                     "100,000 emitted", f"{result['gun_exit']:,} at gun exit",
                     f"{result['C2_transmitted']:,} through C2", f"{result['sample']:,} at specimen",
                     f"{result['sample_nA'] * 1000:.6g} pA weighted", "4 crossovers"):
            self.assertIn(item, page.status.text())
        runs = result["source_sampling"]["runs"]
        self.assertIn(f"{len(runs)} batches", page.status.text())
        for row in runs:
            self.assertIn(f"{row['emitted']:,} emitted · seed {row['seed']}", page.status.toolTip())
        probe = result["geometric_probe"]
        for key, name in (("d50_nm", "D50"), ("d95_nm", "D95"), ("rms_radius_nm", "RMS radius")):
            self.assertIn(f"{name} {probe[key]:.4g} nm", page.probe_details.text())
        self.assertIn(f"Geometric screen {result['geometric_screen']['status']}", page.probe_details.text())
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
        self.assertIn("Reusing", scan.note.text())
        self.assertIn("vacuum probe peak", scan.note.text())
        self.assertNotIn("4,096", scan.note.text())
        self.assertEqual(scan.output, normal_default.scan_dir(), scan.status.text())
        self.assertIn("Saved Normal scan", scan.status.text())
        _, _, _, meta = load_scan(scan.output / "si110.npz")
        dx, dy = meta["scan_registration"]["applied_shift_xy_nm"]
        self.assertIn(f"Vacuum peak correction (x, y) = ({dx*1000:+.2f}, {dy*1000:+.2f}) pm", scan.status.text())
        self.assertIn(f"{meta['counts']['detected']:,} hits", scan.status.text())
        scan.seed.setValue(scan.seed.value()+1)
        self.assertIsNone(scan.output)
        scan.seed.setValue(4721)
        self.assertEqual(scan.output, normal_default.scan_dir())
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
        mode = self.workspace.illumination_bar.mode
        mode.setCurrentIndex(mode.findData("micro_probe"))
        page.restore.click()
        self.finish_load()
        self.assertEqual(mode.currentData(), normal_default.MODE)
        self.assertEqual(page.trial_directory, self.preview)
        self.assertEqual(page._trial_options, (normal_default.MODE, normal_default.options()))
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
        self.assertEqual(dialog.count.currentText(), "4096")

    def test_geometric_failures_are_visible_even_when_crossovers_pass(self):
        probe = dict(sample=50, effective_rays=23., rms_radius_nm=.08, d50_nm=.04,
                     d95_nm=.22, alpha95_mrad=30.)
        result = dict(schema="temsim-population-trace-v1", emitted=100_000, sample=probe["sample"],
                      geometric_probe=probe, gun_crossovers={"status": "PASS"},
                      relative_crossovers={"status": "PASS"})
        result["geometric_screen"] = screen(result)
        with patch("temsim.gui.illumination_controls.QThreadPool"):
            report = BeamReport("hard_edge_lens_fem", result)
        self.addCleanup(report.close)
        report.show_data(fem_report(result), "")
        self.assertIn("Geometric D50  0.04 nm", report.metrics.text())
        self.assertIn("Geometric D95  0.22 nm", report.metrics.text())
        for details in (_probe_summary(result), report.metrics.text()):
            for label in ("Geometric screen FAIL", "D95 > 0.136 nm", "RMS radius > 0.068 nm"):
                self.assertIn(label, details)
            self.assertNotIn("Wave optics", details)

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
            self.assertTrue(any("Normal halo" in label.text() and "Retrace" in label.text()
                                for label in dialog.findChildren(QLabel)))
            dialog.accept()
            self.assertEqual(dialog.settings["current_A"], original | selected)
            self.assertEqual(page.profile["current_A"], original)
            self.assertIsNone(page._rebuild_destination)
            with patch.object(normal_default, "verify", side_effect=ValueError("invalid excitation")):
                page.rebuild.click()
            self.assertEqual(show.call_count, 1)
            self.assertIn("invalid excitation", page.status.text())
