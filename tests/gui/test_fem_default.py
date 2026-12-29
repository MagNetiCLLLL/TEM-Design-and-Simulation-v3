"""The initial FEM view, retrace and downstream tools must describe the same population."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtCore import QProcess, QThreadPool
from PySide6.QtWidgets import QApplication, QLabel

from temsim.fem import normal_default
from tests.fem.test_normal_default import make_trace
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
        self.cache = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("temsim.gui.joint_fem_page.application_cache_root", return_value=self.cache))
        self.launch = self.enterContext(patch.object(self.page.process, "start"))
        self.proposal = self.workspace.single_electron_rays.emission.set_illumination_trial

    def finish_load(self):
        self.assertTrue(QThreadPool.globalInstance().waitForDone(10000))
        self.app.processEvents()
        self.assertIsNone(self.page._load_token)

    def test_fresh_trace_binds_the_measured_population_and_retraces_the_same_options(self):
        page = self.page
        page.start()
        self.finish_load()
        self.assertIn("B · Dual-gap", page.working_point.currentText())
        self.assertIsNone(page.trial_directory)
        self.assertIsNone(page.result)
        self.assertIsNone(page.ray_paths)
        self.assertIsNone(page.projector.inputs)
        self.assertFalse(page.si110.isEnabled())
        self.assertFalse(page.tem_camera.isEnabled())
        self.launch.assert_called_once()
        args = self.launch.call_args.args[1]
        self.assertEqual(args[3:], ["--profile", str(default_fem_profile()), *normal_default.dual_gap_options()])
        directory = page._trial[0]
        self.assertTrue(directory.is_relative_to(self.cache))
        make_trace(directory, page.profile, dual_gap=True)
        page._finished(0, QProcess.NormalExit)
        self.assertEqual(page.trial_directory, directory, page.status.text())
        self.assertEqual(page.projector.inputs[-1], directory)
        self.proposal.assert_called_with(directory / "proposal.json")
        result = page.result
        self.assertEqual(result["emitted"], 100_000)
        drives = result["illumination"]["lenses_A"]
        for item in ("Retraced", "B · Dual-gap", f"C1 {drives['C1']:+.8g} A", f"C2 {drives['C2']:+.8g} A",
                     "Normal B relay", "100 µm C2", "angular_quadrature", "seed 1249",
                     "100,000 emitted", f"{result['gun_exit']:,} at gun exit",
                     f"{result['C2_transmitted']:,} through C2", f"{result['sample']:,} at specimen",
                     f"{result['sample_nA'] * 1000:.6g} pA weighted", "4 crossovers"):
            self.assertIn(item, page.status.text())
        self.assertNotIn("Normal halo", page.status.text())
        for key in ("qpolx", "probe_hp2_hexapole"):
            value = result["illumination"]["current_A"][key]
            self.assertIn(f"{key}  {value:+.10g}", page.status.toolTip())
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
            self.assertEqual(args[args.index("--incident")+1], str(directory))
            self.assertNotIn("--reference", args)
            page.projector.mode.setCurrentIndex(3)
        scan = Si110Dialog(page.total_field_manifest, page.profile, page.trial_directory)
        self.addCleanup(scan.close)
        self.assertEqual(scan.arguments(), ["--illumination", str(directory)])
        self.assertEqual(scan.pixels.currentText(), "Auto · 768 × 768")
        scan.pixels.setCurrentIndex(scan.pixels.findData(1024))
        self.assertEqual(scan.arguments(), ["--illumination", str(directory), "--pixels", "1024"])
        scan.pixels.setCurrentIndex(0)
        scan.variant.setCurrentIndex(scan.variant.findData("installed"))
        self.assertEqual(scan.pixels.currentText(), "Auto · 512 × 512")
        self.assertEqual(scan.arguments(), ["--variant", "installed"])
        scan.variant.setCurrentIndex(scan.variant.findData("illumination"))
        self.assertEqual(scan.pixels.currentText(), "Auto · 768 × 768")
        self.assertIn("Reusing", scan.note.text())
        self.assertIn("vacuum probe peak", scan.note.text())
        self.assertNotIn("4,096", scan.note.text())
        self.assertIsNone(scan.output)
        self.assertIn("Run scan", scan.status.text())
        scan.seed.setValue(scan.seed.value()+1)
        self.assertIsNone(scan.output)
        with patch.object(TEMCameraDialog, "exec", return_value=False) as show, \
                patch("temsim.gui.fem_tem_camera._camera_source", return_value=None) as compatible:
            page.tem_camera.click()
            compatible.assert_any_call(directory, page.profile)
            show.assert_not_called()
            self.assertIn("Retrace the beam", page.status.text())
        with patch.object(page.process, "start") as launch:
            page.retrace.click()
            args = launch.call_args.args[1]
            self.assertTrue(args[1].endswith("illumination.py"))
            self.assertEqual(args[3:], ["--profile", str(default_fem_profile()), *normal_default.dual_gap_options()])
            self.assertNotEqual(page._trial[0], directory)
            with patch.object(normal_default, "verify", side_effect=ValueError("wrong current")) as verify:
                page._finished(0, QProcess.NormalExit)
            verify.assert_called_once()
            self.assertIn("wrong current", page.status.text())
            self.assertEqual(page.trial_directory, directory)

    def test_tem_b_reference_rejects_mismatches_and_retraces_parallel_microprobe(self):
        page = self.page
        page.working_point.setCurrentIndex(page.working_point.findData("tem_b"))
        self.assertEqual(page.illumination_mode, "micro_probe")
        self.finish_load()
        opts = ["--mode", "micro_probe", "--tem-b", "--count", "100000", "--seed", "1249"]
        self.assertEqual(self.launch.call_args.args[1][3:], ["--profile", str(default_fem_profile()), *opts])
        directory, mode, options = page._trial
        self.assertEqual((mode, options), ("micro_probe", opts))
        report = make_trace(directory, page.profile, dual_gap=True)
        with self.assertRaisesRegex(ValueError, "Microprobe"):
            page._show_illumination(*page._trial)
        plan = report["illumination"]
        plan.update(mode="micro_probe", geometry="split", tem_b=True, round_only=True)
        report["microprobe_crossovers"] = report.pop("relative_crossovers")
        del report["geometric_screen"]
        (directory / "proposal.json").write_text(json.dumps(plan), encoding="utf-8")
        (directory / "result.json").write_text(json.dumps(report), encoding="utf-8")
        with patch.object(normal_default, "matches_tem_b", return_value=False) as eligible:
            with self.assertRaisesRegex(ValueError, "Microprobe"):
                page._show_illumination(*page._trial)
            eligible.assert_called_once_with(report, page.profile)
            eligible.return_value = True
            with self.assertRaisesRegex(ValueError, "Microprobe"):
                page._show_illumination(directory, mode, [*opts[:-1], "99"])
            page._finished(0, QProcess.NormalExit)
        self.assertEqual(page.trial_directory, directory, page.status.text())
        self.assertEqual(self.workspace.illumination_bar.mode.currentData(), "micro_probe")
        self.assertIn("Parallel TEM", page.working_point.currentText())
        self.assertIn("Microprobe", page.status.text())
        self.assertNotIn("Normal", page.status.text())
        self.assertIn("Angular spread", page.probe_details.text())
        self.assertEqual(page.projector.inputs[-1], directory)
        self.launch.assert_called_once()
        page.retrace.click()
        self.assertEqual(page._trial[1:], (mode, opts))
        self.assertNotEqual(page._trial[0], directory)

    def test_named_tecnai_cartridge_runs_a_new_trace_and_restores_dual_gap(self):
        page = self.page
        page.working_point.setCurrentIndex(page.working_point.findData(normal_default.DESIGN))
        self.finish_load()
        self.assertIn("tecnai\u6781\u9774", page.working_point.currentText())
        self.assertIsNone(page.result)
        self.assertEqual(page._trial[2], normal_default.options())
        directory = page._trial[0]
        make_trace(directory, page.profile)
        page._finished(0, QProcess.NormalExit)
        self.assertEqual(page.result["illumination"]["geometry"], "installed")
        self.assertIn("tecnai\u6781\u9774", page.status.text())
        scan = Si110Dialog(page.total_field_manifest, page.profile, directory)
        self.addCleanup(scan.close)
        self.assertEqual(scan.pixels.currentText(), "Auto · 512 × 512")
        self.assertEqual(scan.arguments(), ["--illumination", str(directory)])
        page.restore.click()
        self.finish_load()
        self.assertIsNone(page.result)
        self.assertNotEqual(directory, page._trial[0])
        self.assertEqual(page._trial[2], normal_default.dual_gap_options())
        make_trace(page._trial[0], page.profile)
        page._finished(0, QProcess.NormalExit)
        self.assertIsNone(page.result)
        self.assertIn("Dual-gap", page.status.text())

    def test_apply_mode_updates_the_reference_only_after_success(self):
        page = self.page
        page.start()
        self.finish_load()
        folder = page._trial[0]
        make_trace(folder, page.profile, dual_gap=True)
        page._finished(0, QProcess.NormalExit)
        page._run_illumination(normal_default.MODE, normal_default.options())
        page._finished(1, QProcess.CrashExit)
        self.assertIn("B · Dual-gap", page.working_point.currentText())
        self.assertEqual(page.trial_directory, folder)
        page._run_illumination(normal_default.MODE, normal_default.options())
        make_trace(page._trial[0], page.profile)
        page._finished(0, QProcess.NormalExit)
        self.assertEqual(page.working_point.currentData(), normal_default.DESIGN)
        self.assertEqual(self.launch.call_count, 3)
        self.assertIsNone(page._trial)

    def test_legacy_replay_cannot_override_the_default_and_failed_launch_allows_retry(self):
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
        page._replays[default_fem_profile()] = self.cache / "unrelated-replay"
        mode = self.workspace.illumination_bar.mode
        mode.setCurrentIndex(mode.findData("micro_probe"))
        page.restore.click()
        self.finish_load()
        self.assertEqual(mode.currentData(), normal_default.MODE)
        self.assertIsNone(page.trial_directory)
        self.assertEqual(page._trial_options, (normal_default.MODE, normal_default.dual_gap_options()))
        first = page._trial[0]
        page._finished(1, QProcess.CrashExit)
        self.assertIn("failed", page.status.text())
        self.assertTrue(page.retrace.isEnabled())
        page.retrace.click()
        self.assertNotEqual(page._trial[0], first)
        self.assertEqual(page._trial[1:], (normal_default.MODE, normal_default.dual_gap_options()))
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

    def test_rebuild_can_start_from_config_even_without_a_solved_field(self):
        page = self.page
        with patch.object(Path, "is_file", return_value=False):
            page.start()
        self.assertIsNone(page.profile)
        self.assertIsNone(page.result)
        self.assertTrue(page.rebuild.isEnabled())
        with patch.object(FEMExcitationDialog, "exec", return_value=False) as show:
            page.rebuild.click()
            dialog = page.findChild(FEMExcitationDialog)
            self.addCleanup(dialog.close)
            self.assertFalse(dialog.trial_button.isEnabled())
            self.assertTrue(any("Normal halo" in label.text() and "Retrace" in label.text()
                                for label in dialog.findChildren(QLabel)))
            dialog.accept()
            self.assertEqual(dialog.settings["current_A"], normal_default.settings()["current_A"])
            self.assertEqual(dialog.settings["c2_aperture_um"], 100.)
            self.assertIsNone(page._rebuild_destination)
            with patch.object(normal_default, "settings", side_effect=ValueError("invalid excitation")):
                page.rebuild.click()
            self.assertEqual(show.call_count, 1)
            self.assertIn("invalid excitation", page.status.text())

    def test_invalid_B_settings_stop_before_launch_and_leave_tecnai_available(self):
        page = self.page
        with patch.object(normal_default, "dual_gap_drives", side_effect=ValueError("bad B relay")):
            page.start()
            self.finish_load()
            self.launch.assert_not_called()
            self.assertIn("bad B relay", page.status.text())
            page.working_point.setCurrentIndex(page.working_point.findData(normal_default.DESIGN))
            self.finish_load()
            self.launch.assert_called_once()
            self.assertEqual(page._trial[2], normal_default.options())

    def test_bad_inputs_never_launch_or_show_archived_trajectories(self):
        with patch.object(normal_default, "settings", side_effect=ValueError("bad settings")):
            self.page.start()
            self.finish_load()
        self.launch.assert_not_called()
        self.assertIn("bad settings", self.page.status.text())
        self.assertIsNone(self.page.ray_paths)
        self.assertFalse(self.page.retrace.isEnabled())
        self.assertTrue(self.page.rebuild.isEnabled())
