"""TEM camera mode settings, exposure isolation and GUI result identity."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QProcess
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import QApplication

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.relay import reference
from temsim.gui import fem_tem_camera as camera


class TEMCameraDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.manifest = default_fem_profile()
        cls.profile = load_profile(cls.manifest)

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(camera, "bundled_root", return_value=self.root))
        self.enterContext(patch.object(camera, "application_cache_root", return_value=self.root))
        self.read = self.enterContext(patch.object(camera, "_read_camera"))
        self.read.side_effect = self.example
        for mode in ("imaging", "diffraction"):
            folder = self.root / "docs/nanoprobe/data" / ("tem_" + mode)
            folder.mkdir(parents=True)
            (folder / "camera.npz").touch()
            plot = QPixmap(100, 50)
            plot.fill()
            self.assertTrue(plot.save(str(folder / "camera.png")))

    def example(self, directory, profile):
        self.assertIs(profile, self.profile)
        image = directory.name == "tem_imaging"
        return np.ones((2, 2), dtype=int), dict(
            mode="imaging" if image else "diffraction", target=400000 if image else 500,
            underfocus_nm=70 if image else 0, objective_um=30 if image else 0,
            source="bundled", cells=16, seed=4721, exposure_ms=10000, thickness_nm=6.15885, current_pa=1.,
            counts=dict(detected=4, blocked=2, missed=1, unresolved=0, incident=7))

    def dialog(self, **kwargs):
        ui = camera.TEMCameraDialog(self.manifest, self.profile, **kwargs)
        self.addCleanup(ui.close)
        return ui

    def write_trial(self, trial, field):
        trial.mkdir(parents=True)
        data = trial / "landings.npz"
        np.savez(data, current_uA=[.02], label=field)
        digest = hashlib.sha256(data.read_bytes()).hexdigest()
        plan = dict(mode="micro_probe", field_sha256=field, reference=reference(self.profile),
                    geometry="installed", coupled=dict(condition_number=900.))
        report = dict(field_sha256=field, landings_sha256=digest, illumination=plan)
        (trial / "result.json").write_text(json.dumps(report), encoding="utf-8")
        return digest

    def add_installed_example(self):
        base = self.root / "docs/nanoprobe/data/installed_c12"
        digest = self.write_trial(base / "micro_probe", "installed")
        for name in ("tem_imaging", "tem_diffraction"):
            dest = base / name
            dest.mkdir()
            (dest / "camera.npz").touch()
            (dest / "camera.png").write_bytes((base.parent / name / "camera.png").read_bytes())

        def example(directory, profile):
            frame, meta = self.example(directory, profile)
            if directory.parent == base:
                meta.update(source="trial", source_sha256=digest, projection=dict(incident_sha256="installed"))
            return frame, meta

        self.read.side_effect = example
        return base

    def test_installed_and_split_frames_follow_the_selected_illumination(self):
        base = self.add_installed_example()
        ui = self.dialog()
        for index, name in enumerate(("tem_imaging", "tem_diffraction")):
            ui.source.setCurrentIndex(ui.source.findData("installed"))
            ui.mode.setCurrentIndex(index)
            self.assertEqual(ui.source.currentText(), "Installed C1/C2 · Microprobe")
            self.assertEqual(ui.arguments()[-2:], ["--illumination", str(base / "micro_probe")])
            self.assertEqual(ui.output, base / name)
            ui._show(base.parent / name, "Calculated")
            self.assertIsNone(ui.output)
            ui.source.setCurrentIndex(ui.source.findText("Split C1/C2 · reference"))
            self.assertNotIn("--illumination", ui.arguments())
            self.assertEqual(ui.output, base.parent / name)
            ui._show(base / name, "Calculated")
            self.assertIsNone(ui.output)
            ui.defaults.click()
            self.assertEqual(ui.source.currentData(), "tem_b")
            self.assertIsNone(ui.output)
        (base / "tem_diffraction/camera.npz").unlink()
        ui.defaults.click()
        self.assertIsNone(ui.output)
        self.assertTrue(ui.picture.pixmap().isNull())

    def test_current_coordinated_trial_takes_priority_and_never_reuses_a_bundled_frame(self):
        base = self.add_installed_example()
        trial = self.root / "current"
        digest = self.write_trial(trial, "current")
        ui = self.dialog(trial=trial)
        self.assertEqual(ui.source.currentData(), "current")
        self.assertIsNone(ui.output)
        self.assertEqual(ui.arguments()[-2:], ["--illumination", str(trial)])
        ui._show(base / "tem_imaging", "Calculated")
        self.assertIsNone(ui.output)
        result = self.root / "tem_imaging"
        result.mkdir()
        (result / "camera.png").write_bytes((base / "tem_imaging/camera.png").read_bytes())
        frame, meta = self.example(result, self.profile)
        meta.update(source="trial", source_sha256=digest, projection=dict(incident_sha256="installed"))
        self.read.side_effect = None
        self.read.return_value = frame, meta
        ui._show(result, "Calculated")
        self.assertIsNone(ui.output)
        meta["projection"]["incident_sha256"] = "current"
        ui._show(result, "Calculated")
        self.assertEqual(ui.output, result)
        ui.defaults.click()
        self.assertIsNone(ui.output)
        self.assertEqual(ui.source.currentData(), "current")

    def test_installed_illumination_never_silently_switches_to_split_projector_examples(self):
        self.add_installed_example()
        ui = self.dialog()
        ui.source.setCurrentIndex(ui.source.findData("installed"))
        self.read.reset_mock()
        for model in ("nonlinear", "compact", "compact_linear"):
            ui.material.setCurrentIndex(ui.material.findData(model))
            self.assertIsNone(ui.output)
            self.assertEqual(ui.source.currentData(), "installed")
            self.assertIn("--illumination", ui.arguments())
            self.assertEqual(self.dialog(projector_model=model).source.currentText(), "Split C1/C2 · reference")
        self.read.assert_not_called()

    def test_invalid_installed_geometry_removes_example_and_prevents_stale_run(self):
        base = self.add_installed_example()
        ui = self.dialog()
        ui.source.setCurrentIndex(ui.source.findData("installed"))
        path = base / "micro_probe/result.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        report["illumination"]["geometry"] = "split"
        path.write_text(json.dumps(report), encoding="utf-8")
        with patch.object(ui.process, "start") as worker:
            ui.run.click()
            worker.assert_not_called()
        self.assertIsNone(ui.output)
        self.assertEqual(self.dialog().source.findData("installed"), -1)

    def test_camera_modes_and_defaults(self):
        ui = self.dialog()
        self.assertEqual(ui.source.currentData(), "tem_b")
        self.assertIsNone(ui.output)
        ui.source.setCurrentIndex(ui.split_index)
        self.assertIn("4 camera hits", ui.status.text())
        self.assertEqual(ui.output.name, "tem_imaging")
        self.assertEqual(ui.arguments(), [
            "--profile", str(self.manifest), "--mode", "imaging", "--target", "400000",
            "--cells", "16", "--exposure-ms", "10000.0", "--seed", "4721",
            "--underfocus-nm", "70.0", "--objective-um", "30.0"])
        ui.underfocus.setValue(-30.)
        self.assertIsNone(ui.output)
        self.assertTrue(ui.picture.pixmap().isNull())
        self.assertFalse(ui.folder.isEnabled())
        ui.mode.setCurrentIndex(ui.mode.findData("diffraction"))
        self.assertEqual(ui.output.name, "tem_diffraction")
        self.assertNotIn("--underfocus-nm", ui.arguments())
        self.assertNotIn("--objective-um", ui.arguments())
        ui.diffraction_aperture.setValue(140.)
        self.assertEqual(ui.arguments()[-2:], ["--objective-um", "140.0"])
        ui.mode.setCurrentIndex(0)
        self.assertEqual(ui.underfocus.value(), -30.)
        self.assertIsNone(ui.output)
        ui.defaults.click()
        self.assertEqual(ui.source.currentData(), "tem_b")
        self.assertIsNone(ui.output)

    def test_parallel_b_optional_match_restores_either_origin_and_preserves_exposure(self):
        from temsim.fem.diffraction_zoom import nearest
        ui = self.dialog()
        self.assertFalse(ui.auto_match.isChecked())
        self.assertEqual(ui.length.maximum(), 5000.)
        self.assertEqual(ui.magnification.minimum(), 100)
        ui.auto_match.setChecked(True)
        ui.magnification.setValue(100)
        length, distance = nearest("imaging", 100)
        self.assertIn(f"{distance:.3g} A", ui.auto_match.preview.text())
        ui.mode.setCurrentIndex(1)
        self.assertEqual(ui._settings()["target"], length)
        self.assertIn("Return 100×", ui.auto_match.preview.text())
        ui.exposure.setValue(1200.)
        ui.mode.setCurrentIndex(0)
        self.assertEqual(ui.magnification.value(), 100)
        ui.mode.setCurrentIndex(1)
        ui.length.setValue(5000. if length != 5000 else 3000.)
        new_length = ui.length.value()
        ui.mode.setCurrentIndex(0)
        self.assertEqual(ui._settings()["target"], nearest("diffraction", new_length)[0])
        ui.mode.setCurrentIndex(1)
        self.assertEqual(ui._settings()["target"], new_length)
        self.assertEqual(ui.exposure.value(), 1200.)
        ui.defaults.click()
        self.assertFalse(ui.auto_match.isChecked())
        self.assertEqual(ui.length.value(), 50.)

    def test_parallel_b_custom_exposure_targets_survive_mode_and_beam_switches(self):
        ui = self.dialog(mode="diffraction")
        ui.auto_match.setChecked(True)
        ui.length.setValue(4999.75)
        self.assertIn("manual", ui.auto_match.preview.text())
        ui.mode.setCurrentIndex(0)
        self.assertEqual(ui.magnification.value(), 10000)
        ui.mode.setCurrentIndex(1)
        self.assertEqual(ui._settings()["target"], 4999.75)
        ui.source.setCurrentIndex(ui.split_index)
        self.assertTrue(ui.auto_match.isHidden())
        self.assertEqual(ui.length.maximum(), 1200.)
        self.assertEqual(ui.length.value(), 500.)
        ui.source.setCurrentIndex(ui.source.findData("tem_b"))
        self.assertEqual(ui.length.value(), 4999.75)
        ui.length.setValue(5000.)
        self.assertFalse(ui.auto_match.preview.isHidden())
        self.assertEqual(ui._settings()["target"], 5000.)
        ui.material.setCurrentIndex(ui.material.findData("compact_linear"))
        self.assertTrue(ui.auto_match.isHidden())
        self.assertTrue(ui.auto_match.preview.isHidden())

    def test_parallel_b_launch_must_finish_before_si_exposure_and_can_be_reused(self):
        ui = self.dialog()
        self.assertIn("parallel TEM", ui.note.text())
        self.assertIn("2.8 nm/pixel at specimen", ui.note.text())
        self.assertEqual(ui.magnification.value(), 10000)
        self.assertEqual(ui.length.value(), 50.)
        self.assertEqual(ui.exposure.value(), 10000.)
        self.assertEqual(ui.image_aperture.value(), 30.)
        self.assertEqual(ui.diffraction_aperture.value(), 100.)
        self.read.assert_not_called()
        with patch.object(ui.process, "start") as worker:
            ui.run.click()
            args = worker.call_args.args[1]
            self.assertTrue(args[1].endswith("illumination.py"))
            self.assertEqual(args[3:], ["--profile", str(self.manifest), "--mode", "micro_probe", "--tem-b",
                                        "--count", "100000", "--seed", "1249"])
            ui._finished(0, QProcess.NormalExit)
            self.assertIn("No matching", ui.status.text())
            self.assertEqual(worker.call_count, 1)
            ui.run.click()
            trial = ui.destination / "micro_probe"
            self.write_trial(trial, "new")
            path = trial / "result.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            plan = report["illumination"]
            report["emitted"] = 100000
            plan.update(mode="micro_probe", geometry="split", split={"return_plate": True},
                        tem_b=True, round_only=True, count=100000, seed=1249)
            path.write_text(json.dumps(report), encoding="utf-8")
            with patch.object(normal_default, "matches_tem_b", side_effect=lambda r, _: r == report):
                ui._finished(0, QProcess.NormalExit)
                self.assertEqual(worker.call_count, 3)
                args = worker.call_args.args[1]
                self.assertTrue(args[1].endswith("tem_camera.py"))
                self.assertEqual(args[-2:], ["--illumination", str(trial)])
                self.assertEqual(args[args.index("--pitch-um")+1], "28.0")
                self.assertEqual(args[args.index("--target")+1], "10000")
                ui._finished(1, QProcess.CrashExit)
                ui.mode.setCurrentIndex(ui.mode.findData("diffraction"))
                ui.run.click()
                args = worker.call_args.args[1]
                self.assertEqual(args[-2:], ["--illumination", str(trial)])
                self.assertEqual(args[args.index("--target")+1], "50.0")
                self.assertEqual(args[args.index("--objective-um")+1], "100.0")
                self.assertNotIn("--pitch-um", args)
                ui._finished(1, QProcess.CrashExit)
                ui.length.setValue(5000.)
                self.assertEqual(ui.arguments()[ui.arguments().index("--target")+1], "5000.0")
                ui.diffraction_aperture.setValue(0.)
                self.assertEqual(ui.arguments()[ui.arguments().index("--objective-um")+1], "0.0")
                current = self.dialog(trial=trial)
                self.assertEqual(current.source.currentData(), "current")
                self.assertEqual(current._settings()["target"], 10000)
                self.assertEqual(current.arguments()[-2:], ["--illumination", str(trial)])

    def test_normal_b_uses_current_landings_and_distinct_camera_controls(self):
        from temsim.fem.tem_field_camera import FINE_UM, STANDARD_UM
        self.assertEqual(camera.CHIP_PITCHES_UM, (FINE_UM, STANDARD_UM))
        self.add_installed_example()
        trial = self.root / "normal"
        digest = self.write_trial(trial, "normal")
        path = trial / "result.json"
        report = json.loads(path.read_text(encoding="utf-8"))
        plan = report["illumination"]
        plan.update(mode=normal_default.MODE, geometry=normal_default.DUAL_GAP, foil_diameter_um=100.,
                    current_A=normal_default.dual_gap_drives(self.profile),
                    split=dict(schema="split-condenser-v2", return_plate=True, pitch_mm=normal_default.DUAL_PITCH_MM,
                               section_local_zr_mm=dict(midplate=[]), basis_sha256=["a"*64, "b"*64]))
        path.write_text(json.dumps(report), encoding="utf-8")
        ui = self.dialog(trial=trial)
        self.assertEqual(ui.source.currentData(), "tem_b")
        self.assertIsNone(ui.output)
        ui.source.setCurrentIndex(ui.source.findData("current"))
        self.assertIn("Diagnostic", ui.source.currentText())
        self.assertEqual(ui._settings(), ui._settings(defaults=True))
        self.assertIn("convergent", ui.note.text())
        self.assertIsNone(ui.output)
        self.assertEqual(ui.arguments(), [
            "--profile", str(self.manifest), "--mode", "imaging", "--target", "100000",
            "--cells", "2", "--exposure-ms", "1.0", "--seed", "4721",
            "--underfocus-nm", "0.0", "--pitch-um", "2.5", "--objective-um", "100.0",
            "--illumination", str(trial)])
        self.assertFalse(ui.chip.isHidden())
        self.assertIn("Mh · 100,000×", ui.note.text())
        self.assertIn("25 pm/pixel", ui.note.text())
        self.assertIn("51.2 nm field", ui.note.text())
        ui.chip.setCurrentIndex(ui.chip.findData(28.))
        self.assertIn("280 pm/pixel", ui.note.text())
        self.assertEqual(ui.arguments()[ui.arguments().index("--pitch-um")+1], "28.0")
        ui.magnification.setValue(200000)
        self.assertIn("Trial exposure", ui.note.text())
        self.assertTrue(ui.chip.isHidden())
        self.assertNotIn("--pitch-um", ui.arguments())
        ui.magnification.setValue(100000)
        ui.material.setCurrentIndex(ui.material.findData("nonlinear"))
        self.assertTrue(ui.chip.isHidden())
        self.assertNotIn("--pitch-um", ui.arguments())
        ui.material.setCurrentIndex(ui.material.findData("linear"))
        self.assertEqual(ui.chip.currentData(), 28.)
        ui.mode.setCurrentIndex(ui.mode.findData("diffraction"))
        self.assertTrue(ui.chip.isHidden())
        self.assertIn("overlapping diffraction disks", ui.note.text())
        self.assertEqual(ui.arguments(), [
            "--profile", str(self.manifest), "--mode", "diffraction", "--target", "50.0",
            "--cells", "2", "--exposure-ms", "1.0", "--seed", "4721",
            "--objective-um", "280.0", "--illumination", str(trial)])
        ui._show(self.root / "docs/nanoprobe/data/tem_diffraction", "Calculated")
        self.assertIsNone(ui.output)
        ui.length.setValue(75.)
        ui.source.setCurrentIndex(ui.source.findData("installed"))
        self.assertEqual(ui.length.value(), 500.)
        self.assertEqual(ui.magnification.value(), 400000)
        self.assertEqual(ui.exposure.value(), 10000.)
        self.assertEqual(ui.diffraction_aperture.value(), 0.)
        self.assertIn("parallel", ui.note.text())
        ui.source.setCurrentIndex(ui.source.findData("current"))
        self.assertEqual(ui.length.value(), 75.)
        self.assertIsNone(ui.output)
        ui.defaults.click()
        self.assertEqual(ui.source.currentData(), "tem_b")
        self.assertEqual(ui.magnification.value(), 10000)
        ui.source.setCurrentIndex(ui.source.findData("current"))
        self.assertEqual(ui.length.value(), 50.)
        self.assertEqual(ui.chip.currentData(), 2.5)
        self.assertEqual(ui._settings(), ui._settings(defaults=True))
        self.assertEqual(ui.source.currentData(), "current")
        self.assertEqual(ui.sources["current"].digest, digest)
        target = self.root / "docs/nanoprobe/data/tem_diffraction"
        frame, meta = self.example(target, self.profile)
        meta.update(**ui._settings(), source="trial", source_sha256=digest, previous=True,
                    projection=dict(incident_sha256="normal"))
        self.read.side_effect = None
        self.read.return_value = frame, meta
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("convergent exposure", ui.status.text())
        meta.update(convergent=True)
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        meta.update(previous=False)
        meta["projection"].update(
            field=dict(post_objective=dict(z_mm=[1., 1.5, 2.], before_t=[2., 1., 0.], after_t=[2., .75, 0.])),
            geometry=dict(sample_z_mm=1., detector_z_mm=3.),
            calibration=dict(mode="diffraction", branch="normal-b-projection-v2"))
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        from temsim.fem.image_column import ROUND, CENTRES
        p = meta["projection"]
        drives = dict.fromkeys(ROUND, 1.)
        stage = dict(z_mm=CENTRES, currents_a=dict(drives, HP1=0., HP2=0.))
        p["geometry"].update(detector_z_mm=3500., planes_mm=CENTRES)
        p["calibration"].update(branch="normal-b-projection-v3", image_corrector=stage)
        p["field"].update(round_transfer_A=drives, image_insert=stage)
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        from temsim.fem.image_column import JOINT_CENTRES, REVISION
        stage.update(revision=REVISION, z_mm=JOINT_CENTRES, joint_sha256="joint", joint_scale=.65,
                     rotation_rad=dict(HP1=0., HP2=.1, DP=0.))
        p["field"]["transfer_fem"] = dict(shield=True, bore_sha256="joint", scale=.65, hp2_rad=.1)
        stage["currents_a"]["DP"] = 0.
        p["geometry"]["planes_mm"] = JOINT_CENTRES
        p["geometry"].update(pitch_um=28., pixels=2048)
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        p["calibration"]["band_optimized"] = True
        meta["prior_joint"] = True
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        meta["prior_joint"] = False
        meta["prior_band"] = True
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        meta["prior_band"] = False
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        ui.mode.setCurrentIndex(ui.mode.findData("imaging"))
        meta.update(ui._settings())
        p["calibration"]["mode"] = "imaging"
        from temsim.fem.image_column import BAND_CENTRES, DODECA
        p["geometry"]["planes_mm"] = BAND_CENTRES
        p["field"]["transfer_fem"]["auxiliary"] = True
        stage.update(z_mm=BAND_CENTRES, auxiliary_hexapoles=DODECA)
        stage["rotation_rad"].update(HX1=.1, HX2=-.1)
        stage["currents_a"].update(HP1=1., HP2=-1., DP=1., HX1=.2, HX2=-.2)
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        from temsim.fem.post_objective import COEFFICIENTS_T, modes
        p["calibration"]["chromatic_trim"] = True
        stage["post_axis_T"] = list(COEFFICIENTS_T)
        profile = p["field"]["post_objective"]
        profile.update(design="chromatic-imaging-v1", axis_coefficients_T=list(COEFFICIENTS_T))
        trim = modes(np.array([0., .5, 1.]), np.zeros(1))[:, 0, :] @ COEFFICIENTS_T
        profile["after_t"] = (profile["before_t"] + trim).tolist()
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        from temsim.fem.image_cartridge import CENTRE, hardware
        body = hardware()
        stage.pop("post_axis_T")
        stage.update(cartridge_A=dict.fromkeys(body["packs"], .1), local_sha256="shared")
        p["calibration"].pop("chromatic_trim")
        p["calibration"].update(physical_objective=True, currents_a=dict(OL=-12.))
        p["field"]["transfer_fem"].update(hardware=body, local_sha256="shared")
        p["geometry"].update(sample_z_mm=CENTRE-.0000025, stops=[
            dict(key="ol_cartridge", start_mm=CENTRE+body["start_mm"],
                 end_mm=CENTRE+body["stop_mm"], radius_mm=body["inner_mm"])])
        p["field"]["post_objective"] = dict(
            schema="ol-cartridge-v1", main_A=-12., hardware=body, local_sha256="shared",
            bore_radius_mm=body["inner_mm"], z_mm=[CENTRE-.0000025, CENTRE+.5, CENTRE+1.],
            before_t=[2., 1., 0.], after_t=[2., .75, 0.],
            peak_axis_trim_T=.25, leakage=dict(sample_T=0., upstream_peak_T=.02, upstream_rms_T=.02/np.sqrt(2),
                                              z_mm=[-1., 0.], bz_T=[.02, 0.]))
        meta["prior_chromatic"] = True
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("earlier calibration", ui.status.text())
        meta["prior_chromatic"] = False
        ui._show(target, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("pitch differ", ui.status.text())
        p["geometry"]["pitch_um"] = 2.5
        ui._show(target, "Calculated")
        self.assertEqual(ui.output, target)
        self.assertIn("HX1 + HX2 installed", ui.status.text())
        self.assertIn("Wound OL cartridge", ui.status.text())
        ui.chip.setCurrentIndex(ui.chip.findData(28.))
        self.assertIsNone(ui.output)
        self.assertFalse(ui.folder.isEnabled())
        p["geometry"]["pitch_um"] = 28.
        ui._show(target, "Calculated")
        self.assertEqual(ui.output, target)
        plan["foil_diameter_um"] = 75.
        path.write_text(json.dumps(report), encoding="utf-8")
        with patch.object(ui.process, "start") as worker:
            ui.run.click()
            worker.assert_not_called()
        self.assertIn("trial changed", ui.status.text())

    def test_compact_example_has_its_own_archive_and_clears_on_setting_changes(self):
        base = self.root / "docs/nanoprobe/data/projector_bh/compact"
        for name in ("tem_imaging", "tem_diffraction"):
            dest = base / name
            dest.mkdir(parents=True)
            (dest / "camera.npz").touch()
            (dest / "camera.png").write_bytes((base.parent.parent / name / "camera.png").read_bytes())

        def example(directory, profile):
            frame, meta = self.example(directory, profile)
            meta["projection"] = {"field": {"material_model":"nonlinear","compact":True}}
            return frame, meta

        self.read.side_effect = example
        ui = self.dialog(projector_model="compact")
        self.assertEqual(ui.output, base / "tem_imaging")
        ui.mode.setCurrentIndex(ui.mode.findData("diffraction"))
        self.assertEqual(ui.output, base / "tem_diffraction")
        ui.length.setValue(520.)
        self.assertIsNone(ui.output)
        self.assertTrue(ui.picture.pixmap().isNull())

    def test_changed_settings_and_failed_worker_never_keep_previous_plot(self):
        ui = self.dialog(mode="diffraction")
        ui.source.setCurrentIndex(ui.split_index)
        ui.seed.setValue(88)
        ui.cells.setValue(22)
        ui.exposure.setValue(30.)
        ui.length.setValue(650.)
        self.assertIsNone(ui.output)
        with patch.object(ui.process, "start") as worker:
            ui.run.click()
            args = worker.call_args.args[1]
            self.assertTrue(args[1].endswith("tem_camera.py"))
            self.assertEqual(args[2], str(ui.destination))
            self.assertEqual(args[-8:], ["--target", "650.0", "--cells", "22",
                                         "--exposure-ms", "30.0", "--seed", "88"])
            self.assertFalse(ui.run.isEnabled())
            self.assertFalse(ui.length.isEnabled())
            ui._finished(1, QProcess.CrashExit)
        self.assertIn("Exposure stopped", ui.status.text())
        self.assertTrue(ui.run.isEnabled())
        self.assertFalse(ui.folder.isEnabled())
        self.assertIsNone(ui.output)

    def test_linear_shape_examples_are_independent_of_the_nonlinear_compact_trial(self):
        base = self.root / "docs/nanoprobe/data/projector_bh/compact_linear"
        for name in ("tem_imaging", "tem_diffraction"):
            dest = base / name
            dest.mkdir(parents=True)
            (dest / "camera.npz").touch()
            (dest / "camera.png").write_bytes((base.parent.parent / name / "camera.png").read_bytes())

        def example(directory, profile):
            frame, meta = self.example(directory, profile)
            meta["projection"] = dict(field=dict(schema="fem-projector-field-v1", compact=True,
                                                 material_model="linear", shape_normalization="isolated_bz2_integral"))
            return frame, meta

        self.read.side_effect = example
        ui = self.dialog(projector_model="compact_linear")
        for index, name in enumerate(("tem_imaging", "tem_diffraction")):
            ui.mode.setCurrentIndex(index)
            self.assertEqual(ui.output, base / name)
            self.assertIn("design trial", ui.status.text())
            self.assertIn("--compact-projector", ui.arguments())
            self.assertNotIn("--nonlinear-projector", ui.arguments())
            self.assertIn("Bz²", ui.material.toolTip())
        ui.material.setCurrentIndex(ui.material.findData("compact"))
        self.assertIsNone(ui.output)
        ui._show(base / "tem_diffraction", "Calculated")
        self.assertIn("material model", ui.status.text())
        self.read.side_effect = self.example
        ui.defaults.click()
        self.assertEqual(ui.material.currentData(), "linear")
        self.assertNotIn("Bz²", ui.material.toolTip())
        self.assertIn("No saturation", ui.material.toolTip())

    def test_nonlinear_projector_cannot_reuse_linear_camera_frames(self):
        ui = self.dialog(projector_model="nonlinear")
        self.read.assert_not_called()
        for index in (0, 1):
            ui.mode.setCurrentIndex(index)
            self.assertIn("--nonlinear-projector", ui.arguments())
            self.assertNotIn("--compact-projector", ui.arguments())
            self.assertIsNone(ui.output)
            self.assertIn("DL, IL, P1 and P2", ui.status.text())
        dest = self.root / "docs/nanoprobe/data/tem_diffraction"
        ui._show(dest, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("material model", ui.status.text())
        image, meta = self.example(dest, self.profile)
        meta["projection"] = {"field": {"material_model": "nonlinear"}}
        self.read.side_effect = None
        self.read.return_value = image, meta
        ui._show(dest, "Calculated")
        self.assertEqual(ui.output, dest)
        ui.material.setCurrentIndex(ui.material.findData("compact"))
        self.assertIsNone(ui.output)
        self.assertIn("design trial", ui.status.text())
        self.assertEqual(ui.arguments()[-2:], ["--nonlinear-projector", "--compact-projector"])
        ui._show(dest, "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("model or design", ui.status.text())
        meta["projection"]["field"]["compact"] = True
        ui._show(dest, "Calculated")
        self.assertEqual(ui.output, dest)
        self.read.side_effect = self.example
        ui.defaults.click()
        self.assertNotIn("--nonlinear-projector", ui.arguments())
        ui.source.setCurrentIndex(ui.split_index)
        self.assertEqual(ui.output, dest)
        ui.material.setCurrentIndex(ui.material.findData("nonlinear"))
        self.assertIsNone(ui.output)
        self.assertTrue(ui.picture.pixmap().isNull())
        with patch.object(ui.process, "start") as worker:
            ui.run.click()
            self.assertIn("--nonlinear-projector", worker.call_args.args[1])
            self.assertFalse(ui.material.isEnabled())
            ui._finished(1, QProcess.CrashExit)
        self.assertTrue(ui.material.isEnabled())
        self.assertIsNone(ui.output)

    def test_current_trial_is_optional_and_bound_to_the_landing_digest(self):
        trial = self.root / "incident"
        trial.mkdir()
        data = trial / "landings.npz"
        np.savez(data, current_uA=[.02])
        report = dict(field_sha256="field", landings_sha256=hashlib.sha256(data.read_bytes()).hexdigest(),
                      illumination=dict(mode="micro_probe", field_sha256="field", reference=reference(self.profile)))
        (trial / "result.json").write_text(json.dumps(report), encoding="utf-8")
        ui = self.dialog(trial=trial)
        self.assertEqual(ui.source.currentData(), "current")
        self.assertEqual(ui.source.count(), 3)
        self.assertIsNone(ui.output)
        self.assertEqual(ui.arguments()[-2:], ["--illumination", str(trial)])
        ui._show(self.root / "docs/nanoprobe/data/tem_imaging", "Calculated")
        self.assertIsNone(ui.output)
        self.assertIn("illumination differ", ui.status.text())
        data.write_bytes(b"changed")
        with patch.object(ui.process, "start") as worker:
            ui.run.click()
            worker.assert_not_called()
        self.assertIn("trial changed", ui.status.text())
        self.assertEqual(self.dialog(trial=trial).source.findData("current"), -1)

    def test_mismatched_frame_cannot_appear_under_current_mode(self):
        ui = self.dialog(mode="diffraction")
        ui.source.setCurrentIndex(ui.split_index)
        ui._show(ui.output.with_name("tem_imaging"), "Calculated")
        self.assertIsNone(ui.output)
        self.assertFalse(ui.folder.isEnabled())
        self.assertTrue(ui.picture.pixmap().isNull())
        self.assertIn("settings differ", ui.status.text())
