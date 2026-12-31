"""Installed field plots must be tied to the current FEM projection."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication

from temsim.gui.projector_controls import ProjectorBar, load_projection
from temsim.gui.projector_fields import LENSES, post_field_caption


def projection():
    profiles = {}
    drives = {}
    for i, name in enumerate(LENSES):
        centre = 1000. + 100*i
        strength = (-1)**i * (i+1)
        radius = 10.+i
        drives[name] = strength*2.
        profiles[name] = dict(
            gap_center_mm=centre, gap_mm=6., turns=420+i, upper_radius_mm=radius, lower_radius_mm=11.,
            upper_zr_mm=[[centre-20, radius], [centre-3, radius], [centre-3, 22], [centre-20, 22]],
            lower_zr_mm=[[centre+3, 11], [centre+3, 25], [centre+22, 25], [centre+22, 11]],
            coil_start_mm=centre-20, coil_stop_mm=centre+30, coil_length_mm=50.,
            coil_inner_mm=30., coil_outer_mm=55., current_a=drives[name],
            z_mm=[centre-20, centre-5, centre, centre+5, centre+20],
            bz_t=[0., strength/2, strength, strength/2, 0.], fwhm_mm=10.,
            peak_t=strength, peak_z_mm=centre)
    return dict(lens_profiles=profiles, calibration=dict(mode="diffraction", target=50., currents_a=drives),
                field=dict(schema="fem-projector-field-v1", material_model="linear", compact=False),
                geometry=dict(detector="camera"), validation=dict(a_norm=0., b_norm_mm=50.),
                specimen_rays=5, detector_rays=3, detector_pA=.5, blocked=0, missed=0, turned=2,
                energy_source="300 kV", scope="Synthetic field profiles")


class ProjectorFieldDialogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.bar = ProjectorBar()
        self.addCleanup(self.bar.close)
        self.addCleanup(self.bar.reset)
        self.data = projection()

    def finish(self):
        with (patch("temsim.gui.projector_controls.QProcess.start"),
              patch("temsim.gui.projector_controls.application_cache_root", return_value=Path("fake")),
              patch("temsim.gui.projector_controls.load_projection", return_value=(self.data, None))):
            self.bar.bind(Path("dummy"), {}, {"sample": 5}, None)
            self.bar.worker.finished.emit(0, QProcess.NormalExit)

    def test_signed_fields_and_selected_pole_match_projection(self):
        self.assertFalse(self.bar.fields.isEnabled())
        self.finish()
        self.assertIn("2 turned back", self.bar.info.text())
        self.assertTrue(self.bar.fields.isEnabled())
        self.bar.fields.click()
        view = self.bar._field_dialog
        view.table.selectRow(3)
        self.assertEqual(view.table.item(3, 3).text(), "10.000")
        field, section = view.canvas.figure.axes
        curve = next(line for line in field.lines if line.get_label() == "P2")
        np.testing.assert_array_equal(curve.get_xdata(), [-20., -5., 0., 5., 20.])
        np.testing.assert_array_equal(curve.get_ydata(), [0., -2., -4., -2., 0.])
        self.assertIn("P2", section.get_title())
        np.testing.assert_array_equal(section.patches[0].get_xy()[0], [-20., 13.])
        view.full.setChecked(True)
        view.normalize.setChecked(True)
        field, section = view.canvas.figure.axes
        self.assertGreater(section.get_ylim()[1], 55.)
        curve = next(line for line in field.lines if line.get_label() == "P2")
        np.testing.assert_array_equal(curve.get_ydata(), [0., -.5, -1., -.5, 0.])
        self.assertEqual(self.data["lens_profiles"]["P2"]["peak_t"], -4.)
        self.bar.scale.setValue(70.)
        self.assertIsNone(self.bar._field_dialog)
        self.assertFalse(self.bar.fields.isEnabled())

    def test_normal_branch_reports_real_images_separately_from_diffraction_planes(self):
        self.data["calibration"].update(branch="normal-b-projection-v1", intermediate_planes=dict(
            images=[dict(z_mm=1712., a=-54.), dict(z_mm=1968., a=75.)],
            diffraction=[dict(z_mm=1801., b_mm=1.2)]))
        self.finish()
        self.assertIn("2 intermediate images", self.bar.info.text())
        self.assertIn("Normal B", self.bar.info.toolTip())
        self.assertIn("Image 2", self.bar.info.toolTip())
        self.assertIn("Diffraction planes", self.bar.info.toolTip())

    def test_optional_angular_planes_and_unresolved_census(self):
        self.data["post_crossovers"] = dict(
            status="MEASURED", rays=3, count=1, min_shoulder_ratio=1.25,
            waists=[dict(z_mm=1990., from_specimen_mm=390.)])
        self.finish()
        self.assertIn("1990.00", self.bar.crossovers.text())
        self.assertIn("unavailable", self.bar.crossovers.text())
        self.data["post_crossovers"] = dict(status="UNRESOLVED", rays=0, reason="No annular hits")
        self.bar.reset()
        self.finish()
        self.assertIn("No annular hits", self.bar.crossovers.text())
        self.assertNotIn("1990.00", self.bar.crossovers.text())
        self.assertFalse(self.bar.crossovers.toolTip())

    def test_post_field_plot_and_correction_presence_follow_the_projection(self):
        self.data["geometry"].update(detector="flu_screen", sample_z_mm=1600., detector_z_mm=2714.)
        cal = self.data["calibration"]
        cal.update(branch="normal-b-projection-v2")
        p = dict(z_mm=[1600., 1601., 1603., 1606.], before_t=[-2., -1., -.5, 0.],
                 after_t=[-2., -1.2, -.4, 0.])
        self.data["field"]["post_objective"] = p
        self.finish()
        self.assertIn("Cs corrector off", self.bar.info.text())
        self.bar.fields.click()
        view = self.bar._field_dialog
        self.assertIn("fluorescent screen", view.title.text())
        view.objective.click()
        field, delta = view.canvas.figure.axes
        for name, expected in (("Original", "before_t"), ("Shaped", "after_t")):
            line = next(curve for curve in field.lines if curve.get_label() == name)
            np.testing.assert_allclose(line.get_xdata(), [0., 1., 3., 6.])
            np.testing.assert_allclose(line.get_ydata(), p[expected])
        np.testing.assert_allclose(delta.lines[-2].get_ydata(), [0., -200., 100., 0.])
        self.assertTrue(view.table.isHidden())
        view.objective.click()
        self.assertFalse(view.table.isHidden())
        self.bar.reset()
        self.bar.mode.setCurrentIndex(self.bar.mode.findText("Imaging · camera"))
        self.data["geometry"].update(detector="camera")
        cal.update(mode="imaging", target=100000., cs_corrector=dict(z_mm=1625.))
        self.finish()
        self.assertIn("equivalent Cs model", self.bar.info.text())
        self.assertIn("1,625.0000 mm", self.bar.info.toolTip())
        cal["mode"] = "diffraction"
        with self.assertRaisesRegex(ValueError, "correction"):
            post_field_caption(self.data)
        cal.pop("cs_corrector")
        p["after_t"][0] = -1.9
        with self.assertRaisesRegex(ValueError, "specimen handoff"):
            post_field_caption(self.data)

    def test_models_never_share_fields(self):
        self.finish()
        self.bar.fields.click()
        for model in ("compact_linear", "compact", "nonlinear"):
            self.bar.material.setCurrentIndex(self.bar.material.findData(model))
            self.assertIsNone(self.bar._field_dialog)
            self.bar._set_fields(self.data)
            self.assertFalse(self.bar.fields.isEnabled())
        self.bar.material.setCurrentIndex(self.bar.material.findData("linear"))
        self.assertFalse(self.bar.fields.isEnabled())
        self.bar._set_fields(self.data)
        self.bar.mode.setCurrentIndex(3)
        self.assertFalse(self.bar.fields.isEnabled())

    def test_image_hexapoles_follow_mode_and_installed_lens_geometry(self):
        import hashlib
        import json
        from tempfile import TemporaryDirectory

        from temsim.fem.image_column import ROUND, CENTRES, sections
        from temsim.paths import project_root
        from tools.nanoprobe_total_field.whole_ray_diagram import capture_corrector
        self.data["geometry"].update(sample_z_mm=1600., detector_z_mm=3500., planes_mm=CENTRES.copy())
        drives = {k: (-1.)**i for i, k in enumerate(CENTRES)}
        path = project_root()/"configs/physics/image_hex.json"
        stage = dict(z_mm=CENTRES.copy(), currents_a=drives, rotation_rad=dict(HP1=0., HP2=.1),
                     hex_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     round_sha256=hashlib.sha256(json.dumps(sections(), sort_keys=True).encode()).hexdigest())
        cal = self.data["calibration"]
        cal.update(branch="normal-b-projection-v3", mode="imaging", target=100000., image_corrector=stage)
        self.data["field"].update(image_insert=stage, round_transfer_A={k: drives[k] for k in ROUND},
                                  post_objective=dict(z_mm=[1600., 1601., 1602.], before_t=[-2., -1., 0.],
                                                      after_t=[-2., -1.2, 0.]))
        self.bar.mode.setCurrentIndex(self.bar.mode.findText("Imaging · camera"))
        self.finish()
        self.assertIn("Image hexapoles on", self.bar.info.text())
        self.assertIn("TL21", self.bar.info.toolTip())
        self.bar.fields.click()
        view = self.bar._field_dialog
        view.objective.click()
        self.assertIn("HP2", view.detail.text())
        view.insert.click()
        self.assertFalse(view.objective.isChecked())
        overview, transfer, hexapole = view.canvas.figure.axes
        self.assertIn("HP1", hexapole.get_title())
        self.assertEqual(len(hexapole.patches), 19)
        self.assertLess(hexapole.get_xlim()[0], -28.)
        self.assertGreater(hexapole.get_ylim()[1], 28.)
        self.assertIn("TL11", transfer.get_title())
        np.testing.assert_allclose(overview.get_xticks(), list(CENTRES.values()))
        with TemporaryDirectory() as folder:
            output = Path(folder)/"corrector.png"
            capture_corrector(self.app, self.data, output)
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        stage["hex_sha256"] = "changed"
        view._draw()
        self.assertIn("Recalibrate", view.detail.text())
        self.assertFalse(view.canvas.figure.axes)
        cal["mode"] = "diffraction"
        with self.assertRaisesRegex(ValueError, "Hexapole"):
            post_field_caption(self.data)
        drives.update(HP1=0., HP2=0.)
        self.assertIn("Image hexapoles off", post_field_caption(self.data))
        cal["cs_corrector"] = dict(z_mm=1615.)
        with self.assertRaisesRegex(ValueError, "identity"):
            post_field_caption(self.data)
        del cal["cs_corrector"]
        self.data["geometry"]["planes_mm"]["TL12"] += .2
        with self.assertRaisesRegex(ValueError, "position"):
            post_field_caption(self.data)

    def test_incomplete_or_stale_profiles_do_not_remove_ray_overlay(self):
        self.data.pop("lens_profiles")
        self.data.pop("turned")
        self.finish()
        self.assertFalse(self.bar.fields.isEnabled())
        self.assertTrue(self.bar.folder.isEnabled())
        self.assertNotIn("turned back", self.bar.info.text())
        for key, value in (("current_a", -101.), ("z_mm", [0.]), ("fwhm_mm", 99.),
                           ("gap_mm", 7.), ("peak_t", float("nan")), ("upper_zr_mm", [])):
            data = projection()
            data["lens_profiles"]["DL"][key] = value
            self.bar._set_fields(data)
            self.assertFalse(self.bar.fields.isEnabled())

    def shielded_projection(self):
        import hashlib
        import json

        from temsim.fem.image_column import DODECA, JOINT_CENTRES, REVISION, ROUND, sections
        from temsim.paths import project_root
        path = project_root()/"configs/physics/image_hex.json"
        drives = dict.fromkeys(ROUND, 1.)
        stage = dict(revision=REVISION, z_mm=JOINT_CENTRES, currents_a=dict(drives, HP1=0., HP2=0., DP=0.),
                     dodecapole=DODECA, rotation_rad=dict(HP1=0., HP2=.1, DP=.03),
                     joint_sha256="joint", joint_scale=.65,
                     hex_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                     round_sha256=hashlib.sha256(json.dumps(sections(True), sort_keys=True).encode()).hexdigest())
        self.data["geometry"].update(sample_z_mm=1600., detector_z_mm=3500., planes_mm=JOINT_CENTRES)
        self.data["calibration"].update(branch="normal-b-projection-v3", image_corrector=stage,
                                        intermediate_planes=dict(images=[dict(z_mm=1702., a=23.)],
                                                                 diffraction=[dict(z_mm=1810., b_mm=5.)]))
        self.data["field"].update(image_insert=stage, round_transfer_A=drives, post_objective=dict(
            z_mm=[1600., 1601., 1602.], before_t=[-2., -1., 0.], after_t=[-2., -1.2, 0.]))
        self.data["field"]["transfer_fem"] = dict(shield=True, bore_sha256="joint", scale=.65, hp2_rad=.1)
        self.data["post_crossovers"] = dict(status="MEASURED", count=1, rays=3, min_shoulder_ratio=1.25,
                                             waists=[dict(z_mm=1702.51, from_specimen_mm=102.51)])
        return stage

    def test_shielded_insert_and_waist_readout_clear_together_on_mode_change(self):
        from temsim.fem.image_column import JOINT_CENTRES
        self.shielded_projection()
        self.finish()
        self.assertIn("HP + DP off", self.bar.info.text())
        self.assertIn("1702.51", self.bar.crossovers.text())
        self.assertIn("1810.00", self.bar.crossovers.text())
        self.bar.fields.click()
        view = self.bar._field_dialog
        view.insert.click()
        overview, transfer, hexapole, dp = view.canvas.figure.axes
        self.assertIn("shield", transfer.get_title())
        self.assertIn("DP", dp.get_title())
        np.testing.assert_allclose(overview.get_xticks(), list(JOINT_CENTRES.values()))
        self.data["field"]["transfer_fem"]["shield"] = False
        with self.assertRaisesRegex(ValueError, "joint magnetic"):
            post_field_caption(self.data)
        self.bar.scale.setValue(70.)
        self.assertTrue(self.bar.crossovers.isHidden())
        self.assertFalse(self.bar.crossovers.text())

    def imaging_projection(self):
        from temsim.fem.image_column import BAND_CENTRES, DODECA
        stage = self.shielded_projection()
        self.data["calibration"].update(mode="imaging", target=100000., band_optimized=True,
                                        energy_ev=300000.55, high_tension_V=300000.)
        self.data["geometry"].update(planes_mm=BAND_CENTRES, pitch_um=28.)
        self.data["field"]["transfer_fem"]["auxiliary"] = True
        stage.update(z_mm=BAND_CENTRES, auxiliary_hexapoles=DODECA)
        stage["currents_a"].update(HX1=-.125, HX2=.25, HP1=4., HP2=1., DP=5.)
        stage["rotation_rad"].update(HX1=-.04, HX2=.13)
        self.bar.mode.setCurrentIndex(self.bar.mode.findText("Imaging · camera"))
        return stage

    def test_chromatic_trim_requires_matching_coefficients_and_field(self):
        from temsim.fem.post_objective import COEFFICIENTS_T, modes

        stage = self.imaging_projection()
        cal = self.data["calibration"]
        profile = self.data["field"]["post_objective"]
        profile.update(design="chromatic-imaging-v1", axis_coefficients_T=list(COEFFICIENTS_T))
        trim = modes(np.arange(3.), np.zeros(1))[:, 0, :] @ COEFFICIENTS_T
        profile["after_t"] = (profile["before_t"] + trim).tolist()
        stage["post_axis_T"] = list(COEFFICIENTS_T)
        with self.assertRaisesRegex(ValueError, "identity"):
            post_field_caption(self.data)
        cal["chromatic_trim"] = True
        self.finish()
        self.assertIn("OL chromatic trim", self.bar.info.text())
        self.assertIn("fixed axial coefficients", self.bar.info.toolTip())
        self.bar.fields.click()
        self.assertIn("OL chromatic trim", self.bar._field_dialog.title.text())
        stage["post_axis_T"][0] += .1
        with self.assertRaisesRegex(ValueError, "coefficients"):
            post_field_caption(self.data)
        profile["axis_coefficients_T"][0] += .1
        with self.assertRaisesRegex(ValueError, "Recorded field"):
            post_field_caption(self.data)
        stage["post_axis_T"].pop()
        with self.assertRaisesRegex(ValueError, "coefficients"):
            post_field_caption(self.data)
        cal["mode"] = "diffraction"
        with self.assertRaisesRegex(ValueError, "identity"):
            post_field_caption(self.data)

    def cartridge_projection(self):
        from temsim.fem.image_cartridge import CENTRE, hardware

        stage = self.imaging_projection()
        body = hardware()
        stage["cartridge_A"] = {name: i-.5 for i, name in enumerate(body["packs"])}
        stage["local_sha256"] = "shared"
        cal = self.data["calibration"]
        cal["physical_objective"] = True
        cal["currents_a"]["OL"] = -12.
        origin = CENTRE-.0000025
        self.data["geometry"].update(sample_z_mm=origin, stops=[
            dict(key="ol_cartridge", start_mm=CENTRE+body["start_mm"],
                 end_mm=CENTRE+body["stop_mm"], radius_mm=body["inner_mm"])])
        self.data["field"]["transfer_fem"].update(hardware=body, local_sha256="shared")
        self.data["field"]["post_objective"].update(
            schema="ol-cartridge-v1", hardware=body, main_A=-12., local_sha256="shared",
            bore_radius_mm=body["inner_mm"],
            z_mm=[origin, origin+1., origin+2.], after_t=[-2.+1.e-5, -1.1, .0],
            peak_axis_trim_T=.1, leakage=dict(sample_T=1.e-5, upstream_peak_T=1.e-5,
                                             upstream_rms_T=np.sqrt(104./3.)*1.e-6,
                                             z_mm=[-2., -1., 0.], bz_T=[0., 2.e-6, 1.e-5]))
        return stage

    def normal_trace(self):
        from temsim.fem.profiles import default_fem_profile, load_profile
        from tests.fem.test_normal_default import make_trace
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        manifest = default_fem_profile()
        profile = load_profile(manifest)
        report = make_trace(Path(folder.name), profile, dual_gap=True)
        return manifest, profile, report, None, Path(folder.name)

    def test_inserted_sa_foil_is_never_retracted_by_a_projector_change(self):
        bar = self.bar
        with (patch("temsim.gui.projector_controls.QProcess.start") as launch,
              patch("temsim.gui.projector_controls.application_cache_root", return_value=Path("fake"))):
            bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
            bar.bind(*self.normal_trace())
            self.assertFalse(bar.sa.isHidden())
            bar.zoom.setCurrentIndex(bar.zoom.findData(10000))
            self.assertFalse(bar.sa.isHidden())
            bar.sa.setCurrentIndex(bar.sa.findData(200))
            self.assertEqual(launch.call_args.args[1][-2:], ["--selected-area-um", "200"])
            bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
            self.assertEqual(launch.call_args.args[1][-2:], ["--selected-area-um", "200"])
            bar.scale.setValue(60.)
            bar.run()
            self.assertFalse(bar.sa.isHidden())
            self.assertEqual(launch.call_args.args[1][-2:], ["--selected-area-um", "200"])
            bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
            bar.zoom.setCurrentIndex(bar.zoom.findData(200))
            self.assertFalse(bar.sa.isHidden())
            self.assertEqual(launch.call_args.args[1][-2:], ["--selected-area-um", "200"])
            bar.zoom.setCurrentIndex(bar.zoom.count()-1)
            bar.scale.setValue(750.)
            bar.run()
            self.assertFalse(bar.sa.isHidden())
            self.assertEqual(launch.call_args.args[1][-2:], ["--selected-area-um", "200"])
            bar.reset()
            self.assertEqual(bar.sa.currentData(), 200)

    def bind_tem(self, *, projection=None, mode="micro_probe"):
        self.enterContext(patch("temsim.gui.projector_controls._normal_b", return_value=True))
        self.enterContext(patch("temsim.gui.projector_controls.application_cache_root", return_value=Path("fake")))
        launch = self.enterContext(patch("temsim.gui.projector_controls.QProcess.start"))
        self.bar.bind(Path("profile"), {}, dict(illumination=dict(mode=mode), sample=5), None,
                      Path("incident"), projection=projection)
        return launch

    def test_illumination_rebind_holds_physical_currents_and_drops_old_rays(self):
        import json
        from temsim.fem.projection_state import freeze_projection

        bar = self.bar
        bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
        bar.scale.setValue(10000.)
        self.data.update(projection_family="wide", illumination_mode="micro_probe")
        self.data["validation"].update(status="PASS", a_norm=10000., b_norm_mm=0.)
        self.data["calibration"].update(mode="imaging", detector="camera", target=10000., energy_ev=300000.)
        self.data["calibration"]["currents_a"]["OL"] = -11.
        with patch("temsim.gui.projector_controls.load_projection", return_value=(self.data, None)):
            launch = self.bind_tem(projection=Path("initial"))
        self.assertEqual(bar.output, Path("initial"))
        bar.reset()
        self.assertIsNone(bar.output)
        bar.bind(Path("profile"), {}, dict(illumination=dict(mode="nano_probe"), sample=7),
                 None, Path("newbeam"))
        args = launch.call_args.args[1]
        self.assertEqual(args[args.index("--incident")+1], "newbeam")
        self.assertEqual(args[args.index("--projection-family")+1], "wide")
        self.assertEqual(json.loads(args[args.index("--held-projection")+1]), freeze_projection(self.data))
        self.assertIsNone(bar.output)
        bar.run()
        self.assertNotIn("--held-projection", launch.call_args.args[1])

    def test_camera_switch_restores_origin_after_many_to_one_and_reanchors_on_edit(self):
        from temsim.fem.diffraction_zoom import LENGTHS
        bar = self.bar
        bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
        with patch("temsim.fem.diffraction_zoom.nearest",
                   side_effect=lambda mode, target: (500, 1.25) if mode == "imaging" else (2000, 3.5)):
            launch = self.bind_tem()
            self.assertTrue(bar.auto_match.isChecked())
            self.assertEqual(bar.zoom.currentData(), 10000)
            bar.sa.setCurrentIndex(bar.sa.findData(20))
            bar.zoom.setCurrentIndex(bar.zoom.findData(50000))
            self.assertIn("500 mm", bar.match.text())
            calls = launch.call_count
            bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
            self.assertEqual(launch.call_count, calls+1)
            self.assertEqual([bar.length.itemData(i) for i in range(bar.length.count()-1)], list(LENGTHS))
            self.assertEqual(bar.length.currentData(), 500)
            self.assertIn("Return 50,000×", bar.match.text())
            self.assertIn("1.25 A", bar.match.text())
            bar.reset()
            bar.bind(Path("profile"), {}, dict(illumination=dict(mode="nano_probe"), sample=5),
                     None, Path("incident"))
            self.assertIn("Return 50,000×", bar.match.text())
            args = launch.call_args.args[1]
            for flag, value in (("--incident", "incident"), ("--selected-area-um", "20"),
                                ("--mode", "diffraction"), ("--detector", "camera"), ("--target", "500.0")):
                self.assertEqual(args[args.index(flag)+1], value)
            bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
            self.assertEqual(bar.zoom.currentData(), 50000)
            bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
            bar.length.setCurrentIndex(bar.length.findData(5000))
            self.assertIn("Nearest 2,000×", bar.match.text())
            bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
            self.assertEqual(bar.zoom.currentData(), 2000)
            bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
            self.assertEqual(bar.length.currentData(), 5000)

    def test_manual_targets_follow_the_relay_and_receiver_across_illumination_changes(self):
        bar = self.bar
        bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
        self.bind_tem()
        bar.auto_match.setChecked(False)
        self.assertTrue(bar.match.isHidden())
        bar.length.setCurrentIndex(bar.length.findData(1500))
        bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
        bar.zoom.setCurrentIndex(bar.zoom.findData(100000))
        bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
        self.assertEqual(bar.length.currentData(), 1500)
        bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · fluorescent screen"))
        self.assertEqual(bar.scale.value(), 50.)
        self.assertTrue(bar.length.isHidden())
        self.assertFalse(bar.sa.isHidden())
        bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
        bar.material.setCurrentIndex(bar.material.findData("compact_linear"))
        self.assertTrue(bar.auto_match.isHidden())
        self.assertEqual(bar.scale.value(), 50.)
        bar.material.setCurrentIndex(bar.material.findData("linear"))
        self.assertEqual(bar.length.currentData(), 1500)
        self.bind_tem(mode="nano_probe")
        self.assertFalse(bar.length.isHidden())
        self.assertEqual(bar.scale.value(), 1500.)
        self.assertEqual(bar.relay.currentData(), "wide")
        self.bind_tem()
        self.assertEqual(bar.length.currentData(), 1500)
        bar.relay.setCurrentIndex(bar.relay.findData("standard"))
        self.assertTrue(bar.length.isHidden())
        self.assertEqual(bar.scale.value(), 50.)
        bar.relay.setCurrentIndex(bar.relay.findData("wide"))
        self.assertEqual(bar.length.currentData(), 1500)
        bar.auto_match.setChecked(True)
        bar.length.setCurrentIndex(bar.length.count()-1)
        bar.scale.setValue(500.25)
        self.assertIsNone(bar.length.currentData())
        self.assertIn("manual", bar.match.text())
        self.assertTrue(bar.sa.isHidden())
        self.assertFalse(bar.scale.isHidden())
        bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
        self.assertIn("manual", bar.match.text())
        bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
        self.assertEqual(bar.scale.value(), 500.25)
        bar.length.setCurrentIndex(bar.length.findData(500))
        self.assertIn("Nearest", bar.match.text())

    def test_new_beam_does_not_apply_a_pending_projector_edit(self):
        bar = self.bar
        bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
        launch = self.bind_tem()
        bar.zoom.setCurrentIndex(bar.zoom.count()-1)
        bar.scale.setValue(4321.)
        bar.reset()
        launch.reset_mock()
        bar.bind(Path("profile"), {}, dict(illumination=dict(mode="nano_probe"), sample=6),
                 None, Path("changed"))
        launch.assert_not_called()
        self.assertIn("pending", bar.info.text())
        self.assertEqual(bar.scale.value(), 4321.)
        bar.apply.click()
        args = launch.call_args.args[1]
        self.assertEqual(args[args.index("--target")+1], "4321.0")
        self.assertEqual(args[args.index("--incident")+1], "changed")

    def test_custom_editor_does_not_remove_an_inserted_foil_before_an_edit(self):
        bar = self.bar
        bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
        launch = self.bind_tem()
        bar.sa.setCurrentIndex(bar.sa.findData(20))
        bar.cancel()  # The mocked QProcess never emits finished.
        bar.length.setCurrentIndex(bar.length.count()-1)
        self.assertFalse(bar.sa.isHidden())
        bar.apply.click()
        self.assertEqual(bar.length.currentData(), 50)
        args = launch.call_args.args[1]
        self.assertEqual(args[args.index("--selected-area-um")+1], "20")

    def test_all_tem_camera_presets_use_the_fitted_currents_and_restore_each_origin(self):
        from temsim.fem.diffraction_zoom import LENGTHS, nearest
        from temsim.fem.projector_zoom import TARGETS
        bar = self.bar
        image = bar.mode.findText("Imaging · camera")
        diff = bar.mode.findText("Diffraction · camera")
        for mode, origin, other, combo, targets in (("imaging", image, diff, bar.zoom, TARGETS),
                                                    ("diffraction", diff, image, bar.length, LENGTHS)):
            bar.reset()
            bar.mode.setCurrentIndex(origin)
            launch = self.bind_tem()
            for target in targets:
                combo.setCurrentIndex(combo.findData(target))
                expected, distance = nearest(mode, target)
                bar.mode.setCurrentIndex(other)
                self.assertEqual(bar.scale.value(), expected)
                self.assertIn(f"{distance:.3g} A", bar.match.text())
                args = launch.call_args.args[1]
                self.assertEqual(float(args[args.index("--target")+1]), expected)
                bar.mode.setCurrentIndex(origin)
                self.assertEqual(combo.currentData(), target)

    def test_diffraction_capture_binds_requested_length_without_auto_switch(self):
        bar = self.bar
        bar.mode.setCurrentIndex(bar.mode.findText("Diffraction · camera"))
        bar.scale.setValue(2000)
        self.data["calibration"].update(target=2000., diffraction_zoom=dict(
            rotation_deg=-105.33, angle_error_deg=.0002, target_rotation_deg=-105.3302))
        self.data["validation"]["b_norm_mm"] = 2000.
        self.data["geometry"]["stops"] = []
        self.data["diffraction_survey"] = dict(clear_mrad=4.55, usable_mrad=4.6, azimuths=20,
                                               diameter95_nm=200., alpha95_mrad=.01)
        with patch("temsim.gui.projector_controls.load_projection", return_value=(self.data, None)) as read:
            launch = self.bind_tem(projection=Path("capture"))
        launch.assert_not_called()
        self.assertEqual(read.call_args.args[-3:], ("diffraction", "camera", 2000.))
        self.assertEqual(bar.length.currentData(), 2000)
        self.assertIn("Diffraction rotation -105.33000°", bar.info.text())
        self.assertIn("4.55 mrad", bar.info.text())
        self.assertIn("D95 200 nm", bar.info.toolTip())

    def test_reject_unmatched_or_legacy_tem_diffraction_record(self):
        report = dict(illumination=dict(mode="micro_probe"))
        self.data["illumination_mode"] = "micro_probe"
        with (patch("temsim.gui.projector_controls._normal_b", return_value=True),
              patch("temsim.gui.projector_controls.load_profile", return_value=self.data),
              patch("temsim.fem.diffraction_zoom.validate_diffraction") as check):
            with self.assertRaisesRegex(ValueError, "length calibration"):
                load_projection(Path("old"), {}, report, None, "diffraction", "camera", 50.)
            self.data["calibration"]["diffraction_zoom"] = {}
            check.side_effect = ValueError("Mismatched adapter")
            for detector in ("camera", "flu_screen"):
                with self.assertRaisesRegex(ValueError, "Mismatched adapter"):
                    load_projection(Path("old"), {}, report, None, "diffraction", detector, 50.)
            with self.assertRaisesRegex(ValueError, "selected beam"):
                load_projection(Path("old"), {}, report, None, "diffraction", "camera", 55.)
            check.side_effect = None
            self.data["diffraction_survey"] = dict(alpha95_mrad=.01, diameter95_nm=200.)
            report["geometric_probe"] = dict(alpha95_mrad=.01, d95_nm=180.)
            with self.assertRaisesRegex(ValueError, "survey differs"):
                load_projection(Path("old"), {}, report, None, "diffraction", "camera", 50.)

    def test_return_rechecks_current_beam_only_and_calibrate_always_retraces(self):
        bar = self.bar
        image = bar.mode.findText("Imaging · camera")
        diff = bar.mode.findText("Diffraction · camera")
        bar.mode.setCurrentIndex(image)
        self.data["geometry"]["stops"] = []
        with patch("temsim.gui.projector_controls.load_projection", return_value=(self.data, None)) as read:
            launch = self.bind_tem(projection=Path("known"))
            launch.assert_not_called()
            bar.mode.setCurrentIndex(diff)
            self.assertEqual(launch.call_count, 1)
            bar.mode.setCurrentIndex(image)
            self.assertIsNone(bar.worker)
            self.assertIn("Rechecked session result", bar.info.text())
            self.assertEqual(read.call_args.args[0], Path("known"))
            self.assertEqual(launch.call_count, 1)
            bar.apply.click()
            self.assertEqual(launch.call_count, 2)
            bar.worker.finished.emit(0, QProcess.NormalExit)
            bar.mode.setCurrentIndex(diff)
            read.side_effect = ValueError("Corrupt paths")
            bar.mode.setCurrentIndex(image)
            self.assertEqual(launch.call_count, 4)
            self.assertIsNone(bar.output)
            self.assertFalse(bar.fields.isEnabled())
            self.assertIn("Calibrating", bar.info.text())
            read.side_effect = None
            bar.worker.finished.emit(0, QProcess.NormalExit)
            bar.sa.setCurrentIndex(bar.sa.findData(20))
            bar.mode.setCurrentIndex(diff)
            bar.mode.setCurrentIndex(image)
            self.assertEqual(launch.call_count, 7)
            self.assertIsNone(bar.output)
            bar.sa.setCurrentIndex(0)
            bar.worker.finished.emit(0, QProcess.NormalExit)
            bar.bind(Path("profile"), {}, dict(illumination=dict(mode="micro_probe"), sample=5), None,
                     Path("new_incident"))
            self.assertEqual(launch.call_count, 9)
            self.assertIn("new_incident", launch.call_args.args[1])
            self.assertIsNone(bar.output)

    def test_normal_b_imaging_presets_only_retrace_the_bound_specimen_arrivals(self):
        bar = self.bar
        args = self.normal_trace()
        with (patch("temsim.gui.projector_controls.QProcess.start") as launch,
              patch("temsim.gui.projector_controls.application_cache_root", return_value=Path("fake"))):
            bar.mode.setCurrentIndex(bar.mode.findText("Imaging · camera"))
            bar.bind(*args)
            self.assertFalse(bar.zoom.isHidden())
            self.assertTrue(bar.scale.isHidden())
            self.assertEqual(bar.zoom.currentText(), "Mh · 100,000×")
            targets = [100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]
            bands = ["LM"]*3 + ["Mi"]*3 + ["SA"]*3 + ["Mh"]
            for i, (target, band) in enumerate(zip(targets, bands)):
                bar.zoom.setCurrentIndex(i)
                self.assertEqual(bar.zoom.currentText(), f"{band} · {target:,}×")
                self.assertEqual(bar.scale.value(), target)
                self.assertEqual(launch.call_count, i+2)
                command = launch.call_args.args[1]
                self.assertEqual(command[command.index("--incident")+1], str(args[-1]))
                self.assertEqual(float(command[command.index("--target")+1]), target)
            bar.zoom.setCurrentIndex(0)
            bar.mode.setCurrentIndex(0)
            self.assertTrue(bar.zoom.isHidden())
            self.assertFalse(bar.scale.isHidden())
            self.assertEqual(bar.scale.value(), 50.)
            bar.mode.setCurrentIndex(1)
            self.assertEqual(bar.zoom.currentData(), 100)
            bar.material.setCurrentIndex(bar.material.findData("compact_linear"))
            self.assertTrue(bar.zoom.isHidden())
            self.assertEqual(bar.scale.value(), 100000.)
            bar.material.setCurrentIndex(bar.material.findData("linear"))
            self.assertEqual(bar.zoom.currentData(), 100)
            bar.zoom.setCurrentIndex(bar.zoom.count()-1)
            self.assertFalse(bar.scale.isHidden())
            bar.scale.setValue(1250)
            self.assertIn("without an orientation constraint", bar.info.text())
            bar.apply.click()
            command = launch.call_args.args[1]
            self.assertEqual(float(command[command.index("--target")+1]), 1250.)
            with patch.dict(args[2]["illumination"], foil_diameter_um=90.):
                bar.bind(*args)
                self.assertFalse(bar.zoom.isHidden())
                self.assertIsNone(bar.zoom.currentData())
                self.assertEqual(bar.scale.value(), 1250.)

    def test_screen_multipoles_follow_the_relay_in_both_illuminations(self):
        stage = self.cartridge_projection()
        self.data["calibration"].update(target=50000., detector="flu_screen",
                                        probe_screen={"rotation_deg": -105.})
        self.data["geometry"]["detector"] = "flu_screen"
        self.data.update(projection_family="standard", illumination_mode="micro_probe")
        self.assertIn("HP + DP on", post_field_caption(self.data))
        self.data["projection_family"] = "wide"
        with self.assertRaisesRegex(ValueError, "Hexapole excitation"):
            post_field_caption(self.data)
        stage["currents_a"].update(HP1=0., HP2=0., HX1=0., HX2=0., DP=0.)
        for mode in ("nano_probe", "micro_probe"):
            self.data["illumination_mode"] = mode
            self.assertIn("HP + DP off", post_field_caption(self.data))

    def test_zoom_projection_shows_measured_angle_and_chief_ray_field_with_multipoles_off(self):
        stage = self.cartridge_projection()
        args = self.normal_trace()
        zoom = dict(band="LM", rotation_deg=27.00001, target_rotation_deg=27.,
                    angle_error_deg=.00001, multipoles_enabled=False)
        self.data["calibration"].update(target=500., a=-500., zoom=zoom)
        stage["currents_a"].update(HP1=0., HP2=0., HX1=0., HX2=0., DP=0.)
        self.data["validation"].update(a_norm=500., b_norm_mm=1e-8)
        self.data["zoom_survey"] = dict(target=500., target_rotation_deg=27., effective_diameter_um=8.5,
                                        azimuths=16, radial_tolerance=.01, angular_tolerance_deg=.1)
        bar = self.bar
        bar.scale.setValue(500.)
        with (patch("temsim.gui.projector_controls.QProcess.start") as launch,
              patch("temsim.gui.projector_controls.load_projection", return_value=(self.data, None))):
            bar.bind(*args, projection=Path("capture"))
            launch.assert_not_called()
        self.assertEqual(bar.zoom.currentText(), "LM · 500×")
        self.assertIn("Image rotation +27.00001°", bar.info.text())
        self.assertIn("Chief-ray Ø 8.5 µm", bar.info.text())
        self.assertIn("HP + HX + DP off", bar.info.text())
        self.assertIn("16 azimuths", bar.info.toolTip())
        self.assertIn("Final stage to camera", bar.info.toolTip())
        self.assertTrue(bar.fields.isEnabled())
        for lens in ("HX2", "HP1", "DP"):
            with patch.dict(stage["currents_a"], {lens: 1.}), self.assertRaises(ValueError):
                post_field_caption(self.data)
        with patch.dict(zoom, band="Mi"), self.assertRaises(ValueError):
            post_field_caption(self.data)
        with patch("temsim.gui.projector_controls.load_profile", return_value=self.data):
            with self.assertRaisesRegex(ValueError, "magnification calibration"):
                load_projection(args[-1], args[1], args[2], None, "imaging", "camera", 200.)
            with (patch("temsim.fem.projector_zoom.readout", return_value=dict(zoom, rotation_deg=28.)),
                  self.assertRaisesRegex(ValueError, "magnification calibration")):
                load_projection(args[-1], args[1], args[2], None, "imaging", "camera", 500.)

    def test_zoom_rejects_a_previous_calibration_at_the_same_magnification(self):
        self.cartridge_projection()
        _, profile, report, _, folder = self.normal_trace()
        with (patch("temsim.gui.projector_controls.load_profile", return_value=self.data),
              self.assertRaisesRegex(ValueError, "magnification calibration")):
            load_projection(folder, profile, report, None, "imaging", "camera", 100000.)

    def test_physical_objective_shows_wound_hardware_and_unwindowed_field(self):
        from tempfile import TemporaryDirectory
        from tools.nanoprobe_total_field.whole_ray_diagram import capture_corrector

        stage = self.cartridge_projection()
        self.finish()
        self.assertIn("Wound OL cartridge", self.bar.info.text())
        self.assertIn("Upstream peak", self.bar.info.toolTip())
        self.assertNotIn("ideal isolation", self.bar.info.toolTip())
        self.bar.fields.click()
        view = self.bar._field_dialog
        view.objective.click()
        physical, axial, currents, upstream = view.canvas.figure.axes
        hardware = self.data["field"]["post_objective"]["hardware"]
        self.assertEqual(len(physical.patches), 2*(len(hardware["iron"])+len(hardware["packs"])))
        np.testing.assert_allclose(axial.lines[-1].get_ydata(), [-2.+1.e-5, -1.1, 0.])
        self.assertEqual({t.get_text() for t in currents.texts},
                         {f"{k}\n{v:+.3g}" for k, v in stage["cartridge_A"].items()})
        self.assertIn("(A)", currents.get_xlabel())
        np.testing.assert_allclose(upstream.lines[-2].get_ydata(), [0., 2., 10.])
        self.assertIn("Incremental field", view.detail.text())
        with patch.dict(stage["cartridge_A"], {k: -.000151 for k in stage["cartridge_A"]}):
            view._draw()
            legend = view.canvas.figure.axes[2]
            self.assertIn("(mA)", legend.get_xlabel())
            self.assertTrue(all(t.get_text().endswith("-0.151") for t in legend.texts))
        with TemporaryDirectory() as folder:
            output = Path(folder)/"cartridge.png"
            capture_corrector(self.app, self.data, output, objective=True)
            self.assertEqual(output.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
        view.insert.click()
        self.assertFalse(view.objective.isChecked())
        self.assertEqual(len(view.canvas.figure.axes), 6)

    def test_winding_labels_fit_milliampere_and_kiloampere_ranges(self):
        from temsim.gui.objective_cartridge_view import _short_ampere
        for value in (1.e-7, -.00249, .4321, 18.07, 999.99, -1243.1, 37151.48):
            label = _short_ampere(value)
            self.assertLessEqual(len(label), 6)
            self.assertEqual(np.sign(float(label)), np.sign(value))
            self.assertAlmostEqual(float(label), value, delta=.25*abs(value))

    def test_cartridge_handoff_and_aperture_cannot_mix_with_legacy_fields(self):
        stage = self.cartridge_projection()
        cal, geometry = self.data["calibration"], self.data["geometry"]
        profile = self.data["field"]["post_objective"]
        cal["mode"] = "diffraction"
        stage["currents_a"].update(HP1=0., HP2=0., DP=0., HX1=0., HX2=0.)
        self.assertIn("HP + DP off", post_field_caption(self.data))
        with patch.dict(stage["currents_a"], HX1=.1):
            with self.assertRaisesRegex(ValueError, "clocking"):
                post_field_caption(self.data)
        with patch.dict(geometry, stops=[]):
            with self.assertRaisesRegex(ValueError, "aperture"):
                post_field_caption(self.data)
        with patch.dict(cal, physical_objective=False):
            with self.assertRaisesRegex(ValueError, "identity"):
                post_field_caption(self.data)
        with patch.dict(stage, post_axis_T=[1.]):
            with self.assertRaisesRegex(ValueError, "identity"):
                post_field_caption(self.data)
        with patch.dict(stage, local_sha256="changed"):
            with self.assertRaisesRegex(ValueError, "cartridge"):
                post_field_caption(self.data)
        with patch.dict(profile["leakage"], sample_T=0.):
            with self.assertRaisesRegex(ValueError, "handoff"):
                post_field_caption(self.data)
        with patch.dict(profile["hardware"], inner_mm=1.e3):
            with self.assertRaisesRegex(ValueError, "cartridge"):
                post_field_caption(self.data)
        stage["cartridge_A"].pop(next(iter(stage["cartridge_A"])))
        with self.assertRaisesRegex(ValueError, "cartridge"):
            post_field_caption(self.data)

    def test_imaging_air_core_hexapoles_follow_calibrated_clocking_and_joint_fem(self):
        from temsim.fem.image_column import BAND_CENTRES

        stage = self.imaging_projection()
        self.finish()
        self.assertIn("HX1 + HX2 installed", self.bar.info.text())
        self.assertIn("Reference 300,000.550 eV", self.bar.info.text())
        self.assertIn("28 µm camera", self.bar.info.text())
        self.assertIn("High tension 300 kV", self.bar.info.toolTip())
        self.assertIn("HX1   1,900.000 mm   -0.125 A", self.bar.info.toolTip())
        self.bar.fields.click()
        view = self.bar._field_dialog
        view.insert.click()
        overview, _, _, hx1, hx2, dp = view.canvas.figure.axes
        np.testing.assert_allclose(overview.get_xticks(), list(BAND_CENTRES.values()))
        for name, axis, order in (("HX1", hx1, 3), ("HX2", hx2, 3), ("DP", dp, 6)):
            self.assertIn(name, axis.get_title())
            values = axis.collections[0].get_array().ravel()
            angle = np.deg2rad(np.arange(360)+.5)-stage["rotation_rad"][name]
            np.testing.assert_allclose(values, np.sin(order*angle), atol=1.e-12)
        stage["rotation_rad"]["HX1"] = np.nan
        with self.assertRaisesRegex(ValueError, "clocking"):
            post_field_caption(self.data)
        stage["rotation_rad"]["HX1"] = -.04
        self.data["field"]["transfer_fem"]["auxiliary"] = False
        with self.assertRaisesRegex(ValueError, "Auxiliary"):
            post_field_caption(self.data)
