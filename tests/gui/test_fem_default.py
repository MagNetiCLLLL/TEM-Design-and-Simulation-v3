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

    def assert_session_worker(self, args, options):
        self.assertEqual(args[3:-2], ["--profile", str(default_fem_profile()), *options])
        self.assertEqual(args[-2], "--gun-cache-dir")
        self.assertEqual(args[-1], self.page._gun_session.path())
        self.assertTrue(Path(args[-1]).is_dir())
        self.assertNotIn("--gun-cache-dir", self.page._trial[2])

    def test_gun_session_lifetime_is_one_fem_page_and_only_b_uses_it(self):
        from PySide6.QtCore import QEvent, QObject
        from temsim.gui.illumination_controls import tem_b_options

        def launch(page, mode, options):
            page.total_field_manifest = default_fem_profile()
            with patch.object(page.process, "start") as worker:
                JointFEMPage._run_illumination(page, mode, options)
                return worker.call_args.args[1]

        first = launch(self.page, normal_default.MODE, normal_default.dual_gap_options())
        micro = launch(self.page, "micro_probe", tem_b_options())
        self.assertEqual(first[-2:], micro[-2:])
        tecnai = launch(self.page, normal_default.MODE, normal_default.options())
        self.assertNotIn("--gun-cache-dir", tecnai)
        # Exercise the actual Qt owner lifetime separately from the plots.
        other = QObject()
        other.process = QProcess(other)
        other._set_job_controls = Mock()
        other._set_status = Mock()
        second = launch(other, "micro_probe", tem_b_options())
        self.assertNotEqual(first[-1], second[-1])
        folder = Path(second[-1])
        (folder / "partial.npz").write_bytes(b"incomplete")
        other.deleteLater()
        self.app.sendPostedEvents(other, QEvent.Type.DeferredDelete)
        self.assertFalse(folder.exists())
        self.assertTrue(Path(first[-1]).is_dir())

    def test_projector_has_no_authority_over_specimen_readout_or_scan(self):
        page = self.page
        bar = page.projector
        page.result = dict(sample=10, illumination=dict(mode="nano_probe"))
        obs = page.column_observation
        obs.set_holder(True, 5.5, 902)
        scan = page.scan_panel
        scan.nx.setValue(4)
        scan.step.setValue(.02)
        scan.x.setValue(.15)
        settings = [s.value() for s in scan.inputs]
        with patch("temsim.gui.projector_controls.QProcess.start") as launch:
            bar.bind(Path("profile"), {}, page.result, None, Path("beam"))
            bar.projection.setCurrentIndex(bar.projection.findData("diffraction"))
            bar.sa.setCurrentIndex(bar.sa.findData(100))
            page.readout.setCurrentIndex(page.readout.findData("df"))
            count = launch.call_count
            for i, mode in enumerate(("imaging", "diffraction", "imaging"), 1):
                bar.projection.setCurrentIndex(bar.projection.findData(mode))
                self.assertEqual(launch.call_count, count+i)
                self.assertEqual(bar.mode.currentData(), (mode, "flu_screen"))
                self.assertEqual(bar.sa.currentData(), 100)
                self.assertEqual(obs.receiver, "df")
                self.assertEqual(obs.specimen, dict(specimen="amorphous_carbon", thickness_nm=5.5, seed=902))
                self.assertEqual([s.value() for s in scan.inputs], settings)
                args = launch.call_args.args[1]
                self.assertEqual(args[args.index("--incident")+1], "beam")
                self.assertIn("--record-receiver", args)
                self.assertTrue(page.beam_panel.tabs.isTabVisible(page.scan_tab))
            page.readout.setCurrentIndex(page.readout.findData("camera"))
            self.assertEqual(launch.call_count, count+3)
            self.assertEqual(bar.mode.currentData(), ("imaging", "flu_screen"))
            self.assertEqual(obs.receiver, "camera")
            self.assertEqual([s.value() for s in scan.inputs], settings)

    def test_fresh_trace_binds_the_measured_population_and_retraces_the_same_options(self):
        page = self.page
        page.start()
        self.finish_load()
        self.assertIn("B · Dual-gap", page.working_point.currentText())
        self.assertIsNone(page.trial_directory)
        self.assertIsNone(page.result)
        self.assertIsNone(page.ray_paths)
        self.assertFalse(page.ronchi.isEnabled())
        self.assertIsNone(page.projector.inputs)
        self.assertFalse(page.si110.isEnabled())
        self.assertFalse(page.tem_camera.isEnabled())
        self.launch.assert_called_once()
        args = self.launch.call_args.args[1]
        self.assert_session_worker(args, normal_default.dual_gap_options())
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
        self.assertNotIn("Si [110]", page.probe_details.text())
        self.assertNotIn("Geometric screen", page.probe_details.text())
        self.assertFalse(page.view_probe.isEnabled())
        self.assertTrue(page.fit.isEnabled())
        with patch("temsim.gui.projector_controls.QProcess.start") as launch:
            page.projector.mode.setCurrentIndex(0)
            args = launch.call_args.args[1]
            self.assertEqual(args[args.index("--incident")+1], str(directory))
            self.assertNotIn("--reference", args)
            self.assertIn("--record-receiver", args)
            self.assertIn("Sample tab", page.validation_label.text())
            self.assertEqual(page.ronchi.text(), "Probe aberrations…")
            self.assertTrue(page.beam_panel.tabs.isTabVisible(page.receiver_tab))
            page.column_observation.set_holder(True, 4., 731)
            self.assertTrue(page.column_observation.inserted)
            self.assertEqual(page.beam_panel.tabs.currentWidget(), page.receiver_view)
            page.column_observation.set_holder(False, 4., 731)
            self.assertFalse(page.column_observation.inserted)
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
        with patch("temsim.gui.projector_controls.QProcess.start") as launch:
            page.projector.mode.setCurrentIndex(2)
            self.assertTrue(page.si110.isEnabled())
            self.assertIn("actual DF counts", page.validation_label.text())
            self.assertTrue(page.ronchi.isEnabled())
            self.assertFalse(page.beam_panel.tabs.isTabVisible(page.receiver_tab))
            with patch("temsim.gui.fem_ronchigram.RonchigramDialog") as dialog:
                page.ronchi.click()
                dialog.assert_called_once_with(page.total_field_manifest, directory, page.result, page,
                                               allow_exposure=False)
            page.projector.mode.setCurrentIndex(5)
            self.assertEqual(page.projector.mode.currentData(), ("imaging", "flu_screen"))
            self.assertEqual(page.projector.scale.value(), 50000.)
            self.assertIn("--incident", launch.call_args.args[1])
            self.assertFalse(page.si110.isEnabled())
            self.assertFalse(page.tem_camera.isEnabled())
            self.assertNotIn("Si [110]", page.validation_label.text())
            self.assertIn("Vacuum", page.validation_label.text())
            self.assertTrue(page.ronchi.isEnabled())
            self.assertTrue(page.beam_panel.tabs.isTabVisible(page.receiver_tab))
            self.assertTrue(page.beam_panel.tabs.isTabVisible(page.scan_tab))
            self.assertIn("--record-receiver", launch.call_args.args[1])
            page.projector.mode.setCurrentIndex(3)
        with patch.object(page.process, "start") as launch:
            page.retrace.click()
            args = launch.call_args.args[1]
            self.assertTrue(args[1].endswith("illumination.py"))
            self.assert_session_worker(args, normal_default.dual_gap_options())
            self.assertNotEqual(page._trial[0], directory)
            with patch.object(normal_default, "verify", side_effect=ValueError("wrong current")) as verify:
                page._finished(0, QProcess.NormalExit)
            verify.assert_called_once()
            self.assertIn("wrong current", page.status.text())
            self.assertEqual(page.trial_directory, directory)

    def test_probe_trims_are_separate_signed_normal_b_arguments(self):
        from temsim.fem.profiles import load_profile
        from tools.nanoprobe_total_field.illumination import parse_args
        profile = load_profile(default_fem_profile())
        editor = FEMIlluminationDialog("nano_probe", profile, default_fem_profile())
        self.addCleanup(editor.close)
        self.assertNotIn("--probe-current", editor.arguments())
        editor.select_normal_trial(dict(mode="nano_probe", geometry="split_return",
                                        lenses_A=dict(C1=-7.2, C2=-1., C3=-3.8),
                                        current_A=dict(qpolx=-.02), seed=1249, count=100000))
        args = parse_args(["trial", *editor.arguments()])
        self.assertEqual(args.probe_current, [("qpolx", -.02)])
        self.assertEqual(dict(args.current), dict(C1=-7.2, C2=-1., C3=-3.8))
        editor.design.setCurrentIndex(editor.design.findData(normal_default.MG_RELAY))
        self.assertIn("--mg-feg", editor.arguments())
        self.assertNotIn("--probe-current", editor.arguments())
        self.assertNotIn("--current", editor.arguments())
        self.assertTrue(parse_args(["trial", *editor.arguments()]).mg_feg)
        editor.design.setCurrentIndex(editor.design.findData(normal_default.DUAL_GAP))
        self.assertEqual(parse_args(["trial", *editor.arguments()]).probe_current, args.probe_current)
        editor.design.setCurrentIndex(editor.design.findData(normal_default.DESIGN))
        self.assertNotIn("--probe-current", editor.arguments())
        self.assertNotIn("--mg-feg", editor.arguments())

    def test_tem_b_reference_rejects_mismatches_and_retraces_parallel_microprobe(self):
        page = self.page
        page.working_point.setCurrentIndex(page.working_point.findData("tem_b"))
        self.assertEqual(page.illumination_mode, "micro_probe")
        self.finish_load()
        opts = ["--mode", "micro_probe", "--tem-b", "--count", "100000", "--seed", "1249"]
        self.assert_session_worker(self.launch.call_args.args[1], opts)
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
        with patch("temsim.gui.projector_controls.QProcess.start"):
            page.projector.mode.setCurrentIndex(4)
            self.assertIn("0.5 mrad", page.validation_label.text())
            self.assertFalse(page.ronchi.isEnabled())
            self.assertTrue(page.ronchi.isHidden())
            self.assertFalse(page.si110.isEnabled())
            self.assertTrue(page.tem_camera.isEnabled())
            with patch("temsim.gui.fem_tem_camera._camera_source", return_value=None), \
                    patch.object(TEMCameraDialog, "exec") as display:
                page.tem_camera.click()
                display.assert_not_called()
                self.assertIn("arrivals changed", page.status.text())
            page.projector.mode.setCurrentIndex(1)
            self.assertIn("HRTEM", page.validation_label.text())
            self.assertNotIn("0.5 mrad", page.validation_label.text())
            self.assertFalse(page.si110.isEnabled())
            self.assertTrue(page.hrtem.isHidden())
            transfer = dict(status="MEASURED", object_pixel_nm=.28, nyquist_nm_inv=1.79,
                            bandwidth_nm_inv=1.79, underfocus_nm=0., peak_frequency_nm_inv=1.79,
                            peak_ctf=.09, max_phase_step_rad=.03, frequency_nm_inv=[0., 1.79],
                            ctf_min=[0., .08], ctf_mean=[0., .09], ctf_max=[0., .10],
                            energies_eV=[300000.], hits=10, rays=10, scope="No specimen")
            with patch.object(page, "projection", (dict(hrtem_transfer=transfer), None)), \
                    patch("temsim.gui.fem_tem_camera.HRTEMTransferDialog.exec") as show:
                page._sync_validation()
                self.assertFalse(page.hrtem.isHidden())
                page.hrtem.click()
                show.assert_called_once()
                self.assertIn("Nyquist", page.validation_label.text())
            page.projector.mode.setCurrentIndex(3)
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

    def test_illumination_is_never_a_specimen_resolution_verdict(self):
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
            for label in ("Geometric screen", "Si [110]", "0.136 nm", "0.068 nm"):
                self.assertNotIn(label, details)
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
