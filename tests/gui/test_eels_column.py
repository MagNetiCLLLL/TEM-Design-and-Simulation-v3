"""Identity, projection, readout separation and execution in the full-column EELS view."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication, QLabel

from temsim.fem.eels_mesh import FIXED_METADATA
from temsim.gui import eels_column


def _packet():
    from temsim.fem import illumination_mesh as im, projector_mesh as pm

    grid = dict(mesh_id=pm.MESH_ID, mesh_sha256=pm.MESH_SHA256)
    column = dict(
        schema="normal-b-eels-column-v2",
        illumination_sha256="field",
        illumination_seed=1249,
        specimen=dict(seed=91903),
        illumination_mesh=dict(mesh_id=im.MESH_ID, mesh_sha256=im.MESH_SHA256, field_sha256="field"),
        projector=dict(mesh=grid, transfer_fem=dict(mesh=grid)),
        emitted=100000,
        gun_exit=80000,
        C2_transmitted=70000,
        sample=60000,
        passed_projector=5,
        sample_z_mm=1500.0,
        entrance_z_mm=3000.0,
        markers=[[0.0, "Tip"], [700.0, "C2 aperture"], [1500.0, "OL · specimen"], [2700.0, "P2"]],
    )
    sensor = dict(peak_ev=0.0, fwhm_ev=1.3, raw_fwhm_ev=1.0, psf_fwhm_px=1.0, read_noise_e=0.2)
    report = dict(
        column=column,
        sensor=sensor,
        emitted=5,
        entered=5,
        detected=4,
        passed_slit=4,
        ev_per_pixel=1.0,
        field=dict(FIXED_METADATA, residual=1.0e-8),
        slit_ev=None,
        centre_ev=0.0,
        slit_gap_um=1.0,
        stations=[[0.0, "EA"], [105.0, "Prism in"], [317.0, "Prism out"], [522.0, "Slit"], [792.0, "EELS"]],
    )
    pixel = np.array([30, 30, 48, -1, 47])
    counts = np.bincount(pixel[pixel >= 0], minlength=80)
    psf = np.convolve(counts, [0.25, 0.5, 0.25], mode="same")
    readout = psf - 0.025
    column_paths = np.zeros((5, 4, 2))
    column_paths[-1, 2:] = np.nan
    column_paths[:4, -1, 0] = np.arange(4) * 0.1
    local_paths = np.zeros((4, 5, 2))
    local_paths[:, 0, 0] = -column_paths[:4, -1, 0]
    local_paths[:, 3:, 1] = 1.0
    local_paths[-1, -1] = np.nan
    arrays = dict(
        pixel=pixel,
        counts=counts,
        psf_e=psf,
        readout_e=readout,
        loss_axis_ev=np.arange(80) - 30.0,
        source_ids=np.arange(1, 6),
        path_ids=np.array([1, 2, 3, 4, 0]),
        groups=np.array([4, 4, 4, 4, 0]),
        loss_ev=np.array([0.0, 0.0, 18.0, 0.0, 17.0]),
        z_mm=np.array([0.0, 700.0, 1500.0, 3000.0]),
        current_uA=np.array([1.0, 2.0, 3.0, 4.0, 5.0]) * 1.0e-6,
        column_xy_mm=column_paths,
        s_mm=np.array([0.0, 105.0, 317.0, 522.0, 792.0]),
        xy_mm=local_paths,
        by_mt=np.array([0.0, 12.0, 12.0, 0.05, 0.0]),
        gradient_tm=np.array([1.0, -2.0, 0.0, 3.0, 0.0]),
    )
    return report, arrays


def _vacuum_packet():
    report, arrays = _packet()
    report["column"]["specimen"] = dict(model="vacuum", thickness_nm=0.0, lost_energy=0)
    report["column"]["markers"][2][1] = "OL · vacuum"
    arrays["loss_ev"].fill(0.0)
    return report, arrays


def _mono_packet():
    report, arrays = _vacuum_packet()
    column = report["column"]
    column["reference_ev"] = column["specimen"]["mono_ev"] = 300000.5510803412
    report["ev_per_pixel"] = 0.001
    report["sensor"].update(fwhm_ev=0.0045, raw_fwhm_ev=0.003)
    report["measurement"] = dict(half_span_ev=0.004)
    arrays["loss_axis_ev"] = (np.arange(2048) - 1050) * 0.001
    arrays["pixel"] = np.array([1048, 1050, 1050, -1, 1052])
    arrays["counts"] = np.bincount(arrays["pixel"][arrays["pixel"] >= 0], minlength=2048)
    arrays["psf_e"] = np.convolve(arrays["counts"], [0.25, 0.5, 0.25], mode="same")
    arrays["readout_e"] = arrays["psf_e"] + 0.025
    return report, arrays


def _survey_packet():
    report, packet = _mono_packet()
    column = report["column"]
    del column["specimen"]["mono_ev"]
    column.update(emitted=1_179_648, source_sampling=dict(method="cold_feg_mg_v1"))
    report.update(
        stable_focus=True, target_um_ev=13280, guard_gap_mm=0.022, strip_centre_loss_ev=0.615,
        zero_calibration=dict(zero_ev=0.615), survey=dict(frames=3),
    )
    report["sensor"]["peak_ev"] = 0.615
    packet["loss_axis_ev"] += 0.615
    counts = np.array([21, 9, 4, 2, 1, 0])
    survey = dict(
        relative_ev=np.array([0.2, 1.2, 2.2, 3.2, 4.2, 5.2]),
        counts=counts, readout_e=counts - 0.4, psf_e=counts * 0.9, current_pA=counts * 0.02,
    )
    return (report, packet), survey


class ColumnViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(eels_column, "application_cache_root", return_value=self.root))
        self.load = self.enterContext(patch.object(eels_column, "_load", return_value=_packet()))
        self.ui = eels_column.EELSColumnDialog()
        self.addCleanup(self.ui.close)
        self.launch = self.enterContext(patch.object(self.ui.process, "start"))

    def test_both_entry_points_keep_fem_experiment_independent(self):
        from temsim.gui.energy_filter_outputs import EnergyFilterOutputsView
        from temsim.gui.joint_fem_page import JointFEMPage

        for page in (JointFEMPage(), EnergyFilterOutputsView()):
            self.addCleanup(page.close)
            with patch.object(eels_column, "EELSColumnDialog") as dialog:
                page.eels_column.click()
                dialog.assert_called_once_with(page)
                dialog.return_value.exec.assert_called_once()
        self.load.assert_not_called()
        self.launch.assert_not_called()

    def test_opened_run_has_a_distinct_reference_label_and_stale_plots_are_hidden(self):
        self.assertTrue(self.ui.open_result(self.root))
        self.assertIn("reference", self.ui.status.text())
        self.assertIn("11 pA", self.ui.metrics.text())
        self.assertEqual(
            [x.text() for x in self.ui.flow.values],
            ["100,000", "80,000", "70,000", "60,000", "5", "5", "4", "4"],
        )
        self.ui.slit.click()
        self.assertIsNone(self.ui.output)
        self.assertEqual(self.ui.pages.currentWidget(), self.ui.intro)
        self.assertFalse(self.ui.folder.isEnabled())
        self.assertTrue(self.ui.width.isEnabled())
        self.assertTrue(self.ui.open_result(self.root))
        self.assertFalse(self.ui.slit.isChecked())

    def test_vacuum_trace_bypasses_specimen_and_never_submits_the_scattering_seed(self):
        ui = self.ui
        ui.scattering_seed.setValue(987)
        ui.specimen.setCurrentIndex(ui.specimen.findData("vacuum"))
        self.assertTrue(ui.scattering_seed.isHidden())
        self.assertNotIn("Si", ui.dispersion.itemText(ui.stable_indices[480]))
        self.assertFalse(ui.scattering_seed.isEnabled())
        self.assertIn("Vacuum", ui.intro.text())
        self.assertNotIn("Si [110]", ui.intro.text())
        ui.source_seed.setValue(99)
        ui.start()
        self.assertFalse(ui.specimen.isEnabled())
        self.assertEqual(self.launch.call_args.args[1][4:], ["--source-seed", "99", "--vacuum"])
        report, packet = _vacuum_packet()
        report["column"]["illumination_seed"] = 99
        self.load.return_value = report, packet
        ui._finished(0, QProcess.NormalExit)
        self.assertTrue(ui.specimen.isEnabled())
        self.assertIn("Completed trace", ui.status.text())
        self.assertIn("Vacuum", ui.metrics.text())
        self.assertIn("Vacuum", ui.flow.object_plane.text())
        self.assertIn("Vacuum", ui.rays.summary.text())
        self.assertFalse(any("Inelastic" in row[-1].text() for row in ui.rays.paths))
        ui.specimen.setCurrentIndex(ui.specimen.findData("si_110"))
        self.assertIn("Si", ui.dispersion.itemText(ui.stable_indices[480]))
        self.assertIsNone(ui.output)
        self.assertEqual(ui.arguments(), ["--source-seed", "99", "--seed", "987"])
        self.assertFalse(ui.open_result(self.root, fresh=True))
        self.assertIn("does not match", ui.intro.text())

    def test_vacuum_and_silicon_reference_views_and_reuse_are_distinct(self):
        ui = self.ui
        self.assertTrue(ui.open_result(self.root))
        self.assertFalse(ui.spectrum.detail.isHidden())
        report, arrays = _vacuum_packet()
        # Keep off-axis detector counts to test that no Si detail is inferred from them.
        report["measurement"] = dict(low_loss_counts=2, low_loss_peak_ev=18.0)
        self.load.return_value = report, arrays
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.arguments(), ["--vacuum"])
        self.assertTrue(ui.spectrum.detail.isHidden())
        self.assertNotIn("12–22", ui.spectrum.readout.text())
        self.assertEqual(ui.spectrum.landmarks, [("Zero-loss maximum", 0.0)])
        np.testing.assert_allclose(ui.spectrum.plot.viewRange()[0], [-2.0, 2.0])
        ui.spectrum.view.setCurrentIndex(1)
        self.assertGreater(ui.spectrum.plot.viewRange()[0][1], 18.0)
        self.assertEqual(ui.spectrum.lines[0][0].yData.sum(), 4)
        ui.set_inputs(column=self.root)
        self.assertTrue(ui.specimen.isHidden())
        self.assertEqual(ui.arguments(), ["--column", str(self.root)])
        self.assertTrue(ui.open_result(self.root, fresh=True))
        self.assertIn("Vacuum", ui.status.text())
        self.assertNotIn("Si scattering", ui.status.text())
        ui.set_inputs()
        self.load.return_value = _packet()
        self.assertFalse(ui.open_result(self.root, fresh=True))
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.arguments(), [])
        self.assertEqual(ui.flow.object_plane.text(), "Si [110]")
        self.assertFalse(ui.spectrum.detail.isHidden())

    def test_mono_calibration_is_explicit_and_cannot_accept_a_source_spread_trace(self):
        ui = self.ui
        ui.specimen.setCurrentIndex(ui.specimen.findData("mono"))
        self.assertTrue(ui.scattering_seed.isHidden())
        self.assertIn("projector reference", ui.intro.text())
        ui.emitted.setCurrentIndex(ui.emitted.findData(1_048_576))
        ui.source_seed.setValue(39017)
        expected = ["--emitted", "1048576", "--source-seed", "39017", "--vacuum", "--mono"]
        ui.start()
        self.assertEqual(self.launch.call_args.args[1][4:], expected)
        report, packet = _mono_packet()
        report["column"].update(emitted=1_048_576, illumination_seed=39017)
        self.load.return_value = report, packet
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        self.assertIn("300,000.551080 eV", ui.metrics.text())
        self.assertIn("mono at object plane", ui.rays.summary.text())
        ui.specimen.setCurrentIndex(ui.specimen.findData("vacuum"))
        self.assertFalse(ui.open_result(self.root, fresh=True))
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.arguments(), expected)
        ui.set_inputs(column=self.root)
        self.assertEqual(ui.arguments(), ["--column", str(self.root)])
        self.assertTrue(ui.open_result(self.root, fresh=True))
        self.assertIn("mono at object plane", ui.status.text())
        ui.set_inputs()
        report["column"]["specimen"]["mono_ev"] += 0.5
        self.assertFalse(ui.open_result(self.root))
        self.assertIn("projector reference", ui.intro.text())
        del report["column"]["specimen"]["mono_ev"]
        self.assertFalse(ui.open_result(self.root, fresh=True))
        self.assertIn("does not match", ui.intro.text())

    def test_young_source_is_opt_in_and_restricted_to_new_vacuum_launches(self):
        ui = self.ui
        self.assertTrue(ui.cold_feg.isHidden())
        ui.specimen.setCurrentIndex(ui.specimen.findData("vacuum"))
        self.assertFalse(ui.cold_feg.isHidden() or ui.cold_feg.isChecked())
        ui.cold_feg.click()
        self.assertIn("Young", ui.intro.text())
        ui.start()
        self.assertEqual(self.launch.call_args.args[1][4:], ["--vacuum", "--cold-feg"])
        self.assertFalse(ui.cold_feg.isEnabled())
        self.load.return_value = _vacuum_packet()
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("does not match", ui.intro.text())
        self.assertIsNone(ui.output)
        self.assertTrue(ui.cold_feg.isEnabled())
        self.load.return_value[0]["column"]["source_sampling"] = dict(method="cold_feg_young_v1")
        self.assertTrue(ui.open_result(self.root, fresh=True))
        self.assertIn("Cold FEG · Young", ui.status.text())
        ui.cold_feg.click()
        self.assertIsNone(ui.output)
        self.assertFalse(ui.open_result(self.root, fresh=True))
        ui.set_inputs(column=self.root)
        self.assertTrue(ui.cold_feg.isHidden())
        self.assertEqual(ui.arguments(), ["--column", str(self.root)])
        self.assertTrue(ui.open_result(self.root, fresh=True))
        self.assertIn("Cold FEG · Young", ui.status.text())

    def test_young_reference_restores_gun_model_and_preserves_mono_calibration(self):
        ui = self.ui
        self.load.return_value = _mono_packet()
        self.load.return_value[0]["column"]["source_sampling"] = dict(method="cold_feg_young_v1")
        self.assertTrue(ui.open_result(self.root))
        self.assertTrue(ui.cold_feg.isChecked())
        self.assertIn("Cold FEG · Young", ui.status.text())
        self.assertIn("mono at object plane", ui.status.text())
        self.assertEqual(ui.arguments(), ["--vacuum", "--mono", "--cold-feg"])
        ui.specimen.setCurrentIndex(ui.specimen.findData("si_110"))
        self.assertTrue(ui.cold_feg.isHidden())
        self.assertEqual(ui.arguments(), [])
        self.load.return_value = _vacuum_packet()
        self.assertTrue(ui.open_result(self.root))
        self.assertFalse(ui.cold_feg.isChecked())
        self.assertNotIn("Young", ui.status.text())
        self.assertEqual(ui.arguments(), ["--vacuum"])

    def test_murphy_good_source_and_extended_survey_follow_beam_and_preset(self):
        ui = self.ui
        self.assertTrue(ui.mg_feg.isHidden() and ui.survey.isHidden())
        ui.specimen.setCurrentIndex(ui.specimen.findData("vacuum"))
        ui.cold_feg.click()
        ui.mg_feg.click()
        self.assertFalse(ui.cold_feg.isChecked() or ui.survey.isEnabled())
        self.assertEqual(ui.arguments(), ["--vacuum", "--mg-feg"])
        ui.dispersion.setCurrentIndex(ui.stable_indices[ui.high_gain])
        self.assertTrue(ui.survey.isEnabled())
        ui.survey.click()
        self.assertIn("--survey", ui.arguments())
        ui.specimen.setCurrentIndex(ui.specimen.findData("mono"))
        self.assertIn("--mono", ui.arguments())
        self.assertIn("--mg-feg", ui.arguments())
        self.assertNotIn("--survey", ui.arguments())
        self.assertEqual(ui._strip_default(), 0.)
        ui.cold_feg.click()
        self.assertEqual(ui._strip_default(), ui.high_centre_ev)
        self.assertFalse(ui.mg_feg.isChecked())
        ui.specimen.setCurrentIndex(ui.specimen.findData("vacuum"))
        ui.mg_feg.click()
        ui.survey.click()
        ui.emitted.setCurrentIndex(ui.emitted.findData(1_179_648))
        ui.start()
        self.assertFalse(ui.survey.isEnabled())
        self.assertEqual(self.launch.call_args.args[1][4:], [
            "--emitted", "1179648", "--vacuum", "--mg-feg", "--survey", "--dispersion", "13280.0", "--stable-focus",
        ])
        self.load.return_value, survey = _survey_packet()
        self.load.return_value[0]["column"]["mg_relay"] = dict(schema="normal-b-mg-relay-v1")
        with patch.object(eels_column, "_load_survey", return_value=survey):
            ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        ui.set_inputs(column=self.root)
        self.assertTrue(ui.mg_feg.isHidden() and ui.survey.isHidden())
        self.assertNotIn("--mg-feg", ui.arguments())
        self.assertNotIn("--survey", ui.arguments())

    def test_zero_calibration_and_composite_tail_keep_central_counts_and_weighted_current_separate(self):
        ui = self.ui
        self.load.return_value, survey = _survey_packet()
        report, packet = self.load.return_value
        original = {k: v.copy() for k, v in packet.items()}
        with patch.object(eels_column, "_load_survey", return_value=survey) as load:
            self.assertTrue(ui.open_result(self.root), ui.intro.text())
            load.assert_called_once_with(self.root)
        self.assertIn("Murphy–Good", ui.status.text())
        self.assertIn("Original relay", ui.status.text())
        self.assertFalse(ui.open_result(self.root, fresh=True))
        self.assertIn("requires the matched Normal B relay", ui.intro.text())
        with patch.object(eels_column, "_load_survey", return_value=survey):
            self.assertTrue(ui.open_result(self.root))
        self.assertTrue(ui.mg_feg.isChecked() and ui.survey.isChecked())
        self.assertEqual(ui.flow.values[-1].text(), "4")
        spec = ui.spectrum
        self.assertFalse(spec.detail.isHidden())
        self.assertIn("relative to ZLP", spec.plot.getAxis("bottom").labelText)
        self.assertIn(("Zero-loss maximum", 0.0), spec.landmarks)
        np.testing.assert_allclose(spec.half_line.xData, [-0.002, 0.002])
        self.assertGreater(spec.detail.viewRange()[0][1], 5)
        np.testing.assert_array_equal(spec.lines[0][0].yData, packet["counts"])
        np.testing.assert_array_equal(spec.lines[-1][0].yData, survey["counts"])
        np.testing.assert_array_equal(spec.lines[-1][2].xData, survey["relative_ev"])
        spec.current.click()
        self.assertIsNone(spec.half_line)
        self.assertAlmostEqual(spec.lines[0][0].yData.sum(), 11.0)
        np.testing.assert_array_equal(spec.lines[-1][0].yData, survey["current_pA"])
        spec.view.setCurrentIndex(2)
        self.assertIn("channel", spec.plot.getAxis("bottom").labelText)
        self.assertIn("eV", spec.detail.getAxis("bottom").labelText)
        spec.current.click()
        np.testing.assert_array_equal(spec.half_line.xData, [1048, 1052])
        for key, value in original.items():
            np.testing.assert_array_equal(packet[key], value)
        report.pop("survey")
        self.assertFalse(ui.open_result(self.root, fresh=True))
        self.assertTrue(ui.open_result(self.root))
        self.assertTrue(spec.detail.isHidden())

    def test_invalid_survey_and_weight_mismatches_are_rejected(self):
        self.load.return_value, survey = _survey_packet()
        report, packet = self.load.return_value
        report["strip_centre_loss_ev"] = -0.15
        self.assertFalse(self.ui.open_result(self.root))
        self.assertIn("zero-loss reference", self.ui.intro.text())
        report["strip_centre_loss_ev"] = report["zero_calibration"]["zero_ev"]
        survey["relative_ev"][1] = 0.0
        with patch.object(eels_column, "_load_survey", return_value=survey):
            self.assertFalse(self.ui.open_result(self.root))
            self.assertIn("survey", self.ui.intro.text())
        report.pop("survey")
        packet["weighted_counts"] = packet["counts"].copy()
        self.assertFalse(self.ui.open_result(self.root))
        self.assertIn("Weighted spectrum", self.ui.intro.text())

    def test_weighted_subpixel_response_and_survey_are_distinct_from_count_readout(self):
        from temsim.fem import eels_sensor

        self.load.return_value, survey = _survey_packet()
        report, packet = self.load.return_value
        report["column"]["mg_relay"] = dict(schema="normal-b-mg-relay-v1")
        report.update(pixels=2048, pitch_um=14., active_height_mm=1.)
        report["sensor"].update(psf_fwhm_px=2.52, read_noise_e=12.)
        p = packet["pixel"]
        # One subpixel impact near the height boundary loses part of its PSF.
        packet["detector_x_mm"] = (p + [.1, .55, .9, .5, .6] - 1024) * .014
        packet["detector_y_mm"] = np.array([.498, 0., 0., np.nan, 0.])
        survey["psf_pA"] = survey["current_pA"] * .98
        with patch.object(eels_column, "_load_survey", return_value=survey):
            self.assertTrue(self.ui.open_result(self.root), self.ui.intro.text())
        self.assertIn("MG matched", self.ui.status.text())
        spec = self.ui.spectrum
        original_text = spec.readout.text()
        hit = p >= 0
        expected = eels_sensor._spread(
            packet["detector_x_mm"][hit]/.014+1024, packet["detector_y_mm"][hit]/.014,
            2048, 1./.014, 2.52, weights=packet["current_uA"][hit]*1e6,
        )
        with patch.object(eels_sensor, "_spread", wraps=eels_sensor._spread) as kernel:
            spec.current.click()
            self.assertEqual(len(spec.lines[0]), 2)
            self.assertAlmostEqual(spec.lines[0][0].yData.sum(), 11.)
            self.assertLess(spec.lines[0][1].yData.sum(), 11.)
            np.testing.assert_array_equal(spec.lines[0][1].yData, expected)
            np.testing.assert_array_equal(spec.lines[-1][1].yData, survey["psf_pA"])
            self.assertIn("Weighted ZLP FWHM", spec.readout.text())
            self.assertIn("Outer half span", spec.readout.text())
            self.assertNotIn("readout", spec.readout.text())
            np.testing.assert_allclose(spec.half_line.yData, expected.max()*.5)
            i = np.argmax(expected)
            width = eels_sensor._width(packet["loss_axis_ev"], expected, spec.valid, i)
            self.assertAlmostEqual(spec.weighted_width_ev, width)
            self.assertAlmostEqual(spec.weighted_span_ev, np.ptp(spec.half_line.xData))
            spec.view.setCurrentIndex(2)
            spec.current.click()
            self.assertEqual(spec.readout.text(), original_text)
            np.testing.assert_array_equal(spec.lines[0][2].yData, packet["readout_e"])
            spec.current.click()
            kernel.assert_called_once()
        survey["psf_pA"][:] = -1.
        with patch.object(eels_column, "_load_survey", return_value=survey):
            self.assertFalse(self.ui.open_result(self.root))
            self.assertIn("survey PSF current", self.ui.intro.text())

    def test_weighted_mono_resolves_islands_without_read_noise_and_rejects_bad_positions(self):
        self.load.return_value = report, packet = _mono_packet()
        report.update(pixels=2048, pitch_um=14., active_height_mm=1.)
        report["sensor"].update(psf_fwhm_px=0.)
        p = packet["pixel"] = np.array([1048, 1050, 1050, -1, 1078])
        packet["counts"] = np.bincount(p[p >= 0], minlength=2048)
        packet["detector_x_mm"] = (p+.5-1024)*.014
        packet["detector_y_mm"] = np.zeros(5)
        self.assertTrue(self.ui.open_result(self.root), self.ui.intro.text())
        spec = self.ui.spectrum
        spec.current.click()
        self.assertAlmostEqual(spec.weighted_width_ev, .001)
        self.assertAlmostEqual(spec.weighted_span_ev, .028)
        self.assertIn("2 half-height intervals", spec.readout.text())
        self.assertIn("1 meV", spec.readout.text())
        self.assertEqual(spec.zero.getAxis("bottom").scale, 1000.)
        self.assertGreaterEqual(spec.zero.viewRange()[0][1], .028)
        packet["detector_x_mm"][2] += 1.
        self.assertFalse(self.ui.open_result(self.root))
        self.assertIn("Invalid EELS coordinates", self.ui.intro.text())

    def test_mono_spectrum_labels_and_zoom_preserve_native_channels(self):
        report, arrays = _mono_packet()
        self.load.return_value = report, arrays
        self.assertTrue(self.ui.open_result(self.root))
        spec = self.ui.spectrum
        self.assertIn("4.5 meV readout", spec.readout.text())
        self.assertIn("half maximum 4 meV", spec.readout.text())
        self.assertFalse(spec.zero.isHidden())
        self.assertTrue(spec.detail.isHidden())
        for plot, extent in ((spec.plot, 0.06), (spec.zero, 0.012)):
            axis = plot.getAxis("bottom")
            self.assertEqual(axis.scale, 1000.0)
            self.assertIn("meV", axis.labelText)
            np.testing.assert_allclose(plot.viewRange()[0], [-extent, extent])
        np.testing.assert_allclose(spec.half_line.xData, [-0.002, 0.002])
        spec.plot.setXRange(-0.005, 0.005, padding=0)
        manual = spec.plot.viewRange()
        spec.psf.click()
        np.testing.assert_array_equal(spec.plot.viewRange(), manual)
        spec.view.setCurrentIndex(1)
        self.assertEqual(spec.plot.getAxis("bottom").scale, 1.0)
        self.assertIn("(eV)", spec.plot.getAxis("bottom").labelText)
        np.testing.assert_allclose(spec.plot.viewRange()[0], [-1.0505, 0.9975])
        spec.view.setCurrentIndex(2)
        np.testing.assert_array_equal(spec.half_line.xData, [1048, 1052])
        np.testing.assert_array_equal(spec.lines[0][0].yData, arrays["counts"])
        spec.view.setCurrentIndex(0)
        self.load.return_value = _vacuum_packet()
        self.assertTrue(self.ui.open_result(self.root))
        self.assertEqual(spec.plot.getAxis("bottom").scale, 1.0)
        self.assertNotIn("meV", spec.readout.text())

    def test_ray_ids_flip_only_local_x_and_angle_never_resets_zoom(self):
        self.assertTrue(self.ui.open_result(self.root))
        rays = self.ui.rays
        self.assertEqual(rays.extent, 3792.0)
        self.assertEqual(len(rays.markers), 9)
        branch = next(row for row in rays.paths if row[4].text().endswith("Inelastic  1"))
        self.assertAlmostEqual(branch[2][0, 3, 0], 0.2)
        self.assertEqual(branch[2][0, -1, 1], 1.0)
        rays.plot.setRange(xRange=(2880.0, 3100.0), yRange=(-0.005, 0.005), padding=0.0)
        bounds = rays.plot.viewRange()
        rays.angle.yz.click()
        np.testing.assert_array_equal(rays.plot.viewRange(), bounds)
        self.assertAlmostEqual(branch[0].yData[-2], 1.0)
        rays.references.click()
        self.assertTrue(all(not mark.isVisible() for mark, _ in rays.markers))
        rays.stops.click()
        self.assertTrue(all(row[0].isVisible() for row in rays.paths))
        self.assertLess(rays.plot.viewRange()[0][0], 0.0)
        self.assertGreater(rays.plot.viewRange()[0][1], 3792.0)

    def test_mismatched_segment_and_sensor_records_never_display(self):
        for key, at in (
            ("source_ids", 2),
            ("pixel", 0),
            ("groups", 3),
            ("xy_mm", (0, 0, 0)),
            ("counts", 1),
            ("z_mm", 0),
        ):
            report, a = _packet()
            a[key][at] += 1
            self.load.return_value = report, a
            with self.subTest(key=key):
                self.assertFalse(self.ui.open_result(self.root))
                self.assertEqual(self.ui.pages.currentWidget(), self.ui.intro)
                self.assertIsNone(self.ui.output)

    def test_expanded_scale_preserves_physical_ticks_and_manual_zoom_during_rotation(self):
        self.assertTrue(self.ui.open_result(self.root))
        rays = self.ui.rays
        original = rays.paths[-1][0].yData.copy()
        rays.expand.click()
        self.assertTrue(rays.axis.expanded)
        np.testing.assert_allclose(0.01 * np.sinh(rays.paths[-1][0].yData), original)
        ticks = rays.axis.tickValues(-8.0, 8.0, 660.0)[0][1]
        values = rays.axis.tickStrings(ticks, 1.0, 1.0)
        self.assertIn("0", values)
        self.assertIn("-1", values)
        self.assertIn("0.01", values)
        np.testing.assert_allclose(np.asarray(values, float), 0.01 * np.sinh(ticks))
        rays.plot.setRange(xRange=(150.0, 300.0), yRange=(-0.1, 0.1), padding=0.0)
        before = rays.plot.viewRange()
        rays.angle.yz.click()
        self.assertTrue(rays.expand.isChecked())
        np.testing.assert_array_equal(rays.plot.viewRange(), before)
        rays.angle.xz.click()
        rays.expand.click()
        np.testing.assert_array_equal(rays.paths[-1][0].yData, original)

    def test_no_duplicate_fringe_from_the_retracted_camera(self):
        _, a = self.load.return_value
        a["z_mm"] = np.insert(a["z_mm"], -1, 2950.0)
        a["column_xy_mm"] = np.insert(a["column_xy_mm"], -1, a["column_xy_mm"][:, -1], axis=1)
        a["column_xy_mm"][:, -2, 0] = 0.4
        self.assertTrue(self.ui.open_result(self.root))
        group = next(row for row in self.ui.rays.paths if row[4].text().endswith("Inelastic  1"))
        self.assertEqual(group[1][3], 2950.0)
        self.assertEqual(group[1][4], 3000.0)
        self.assertAlmostEqual(group[2][0, 3, 0], 0.4)
        self.assertAlmostEqual(group[2][0, 4, 0], 0.2)
        self.assertTrue(np.all(np.diff(group[1]) > 0.0))
        a["s_mm"][0] = -50.0
        self.assertFalse(self.ui.open_result(self.root))

    def test_noise_and_psf_are_separate_and_do_not_mutate_counts(self):
        self.assertTrue(self.ui.open_result(self.root))
        spectrum = self.ui.spectrum
        packet = self.load.return_value[1]
        self.assertEqual(len(spectrum.lines), 3)
        self.assertEqual(spectrum.lines[0][2].yData.min(), -0.025)
        self.assertFalse(spectrum.lines[0][1].isVisible())
        spectrum.psf.click()
        self.assertTrue(spectrum.lines[0][1].isVisible())
        spectrum.view.setCurrentIndex(2)
        raw, psf, readout = spectrum.lines[0]
        np.testing.assert_array_equal(raw.yData, packet["counts"])
        np.testing.assert_array_equal(psf.yData, packet["psf_e"])
        np.testing.assert_array_equal(readout.yData, packet["readout_e"])
        self.assertEqual(raw.yData.sum(), 4)
        self.assertEqual(int(raw.xData[0] * 10), -5)

    def test_field_and_calibrated_channels(self):
        report, packet = self.load.return_value
        packet["calibrated"] = (packet["loss_axis_ev"] > -5) & (packet["loss_axis_ev"] < 45)
        self.assertTrue(self.ui.open_result(self.root))
        self.assertIn("outside calibration", self.ui.spectrum.cursor.text())
        field = self.ui.field_view
        np.testing.assert_array_equal(field.curves[0].yData, packet["by_mt"])
        np.testing.assert_array_equal(field.curves[1].yData, packet["gradient_tm"])
        packet["gradient_tm"][0] = np.nan
        self.assertFalse(self.ui.open_result(self.root))

    def test_emission_control_validates_fresh_runs_and_restores_reference_count(self):
        ui = self.ui
        self.assertEqual(ui.emitted.currentData(), 100_000)
        self.assertTrue(ui.open_result(self.root))
        ui.emitted.setCurrentIndex(ui.emitted.findData(200_000))
        self.assertIsNone(ui.output)
        ui.start()
        self.assertFalse(ui.emitted.isEnabled())
        self.assertEqual(self.launch.call_args.args[1][4:], ["--emitted", "200000"])
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("does not match", ui.intro.text())
        self.assertTrue(ui.emitted.isEnabled())
        self.load.return_value[0]["column"]["emitted"] = 200_000
        ui.start()
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        self.assertEqual(ui.flow.values[0].text(), "200,000")
        ui.emitted.setCurrentIndex(0)
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.emitted.currentData(), 200_000)
        self.assertEqual(ui.arguments(), ["--emitted", "200000"])

    def test_launch_524288_reloads_and_preserves_previous_counts(self):
        ui = self.ui
        self.assertEqual(ui.emitted.currentData(), 100_000)
        self.assertEqual(
            [ui.emitted.itemData(i) for i in range(ui.emitted.count())],
            [100_000, 131_072, 200_000, 400_000, 524_288, 1_048_576, 1_179_648, 1_310_720],
        )
        ui.emitted.setCurrentIndex(ui.emitted.findData(524_288))
        self.assertIn("524,288 electrons", ui.status.text())
        ui.start()
        self.assertIn("524,288 electrons from gun", ui.status.text())
        self.assertEqual(self.launch.call_args.args[1][4:], ["--emitted", "524288"])
        self.load.return_value[0]["column"]["emitted"] = 524_288
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        self.assertEqual(ui.flow.values[0].text(), "524,288")
        ui.emitted.setCurrentIndex(0)
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.emitted.currentData(), 524_288)
        ui.set_inputs(self.root / "column")
        self.assertNotIn("--emitted", ui.arguments())
        self.assertNotIn("524,288", ui.status.text())
        self.assertIn("launch count", ui.column_button.toolTip())
        ui.reset.click()
        self.assertEqual(ui.arguments(), ["--emitted", "524288"])

    def test_seed_controls_validate_new_launches_and_restore_archived_values(self):
        ui = self.ui
        column = self.load.return_value[0]["column"]
        self.assertEqual((ui.source_seed.value(), ui.scattering_seed.value()), (1249, 91903))
        self.assertEqual(ui.arguments(), [])
        ui.emitted.setCurrentIndex(ui.emitted.findData(1_048_576))
        ui.source_seed.setValue(0)
        self.assertEqual(ui.arguments(), ["--emitted", "1048576", "--source-seed", "0"])
        ui.scattering_seed.setValue(123456)
        ui.start()
        args = ["--emitted", "1048576", "--source-seed", "0", "--seed", "123456"]
        self.assertEqual(self.launch.call_args.args[1][4:], args)
        self.assertFalse(ui.source_seed.isEnabled() or ui.scattering_seed.isEnabled())
        column["emitted"] = 1_048_576
        column["illumination_seed"] = 0
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("does not match", ui.intro.text())
        column["specimen"]["seed"] = 123456
        ui.start()
        ui._finished(0, QProcess.NormalExit)
        self.assertEqual(ui.flow.values[0].text(), "1,048,576")
        self.assertIn("Completed trace", ui.status.text())
        ui.seed_reset.click()
        self.assertIsNone(ui.output)
        self.assertEqual(ui.arguments(), ["--emitted", "1048576"])
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.arguments(), args)
        ui.source_seed.setValue(1249)
        self.assertIsNone(ui.output)
        self.assertEqual(ui.arguments(), ["--emitted", "1048576", "--seed", "123456"])
        self.assertFalse(ui.open_result(self.root, fresh=True))
        del column["illumination_seed"], column["specimen"]["seed"]
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.arguments(), ["--emitted", "1048576"])

    def test_reuse_keeps_column_seeds_out_of_the_submitted_arguments(self):
        ui = self.ui
        ui.emitted.setCurrentIndex(ui.emitted.findData(131_072))
        ui.source_seed.setValue(2**31 - 1)
        ui.scattering_seed.setValue(0)
        column, field = self.root / "column", self.root / "field.npz"
        ui.set_inputs(column, field)
        self.assertTrue(ui.seed_controls.isHidden())
        self.assertFalse(ui.source_seed.isEnabled() or ui.scattering_seed.isEnabled())
        ui.start()
        self.assertEqual(self.launch.call_args.args[1][4:], ["--column", str(column), "--field", str(field)])
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Sobol seed 1249", ui.status.text())
        self.assertIn("Si scattering seed 91903", ui.status.text())
        ui.set_inputs(field=field)
        self.assertFalse(ui.seed_controls.isHidden())
        self.assertTrue(ui.source_seed.isEnabled() and ui.scattering_seed.isEnabled())
        self.assertEqual(
            ui.arguments(),
            ["--emitted", "131072", "--source-seed", "2147483647", "--seed", "0", "--field", str(field)],
        )

    def test_reused_column_owns_emission_but_reused_field_does_not(self):
        ui = self.ui
        ui.emitted.setCurrentIndex(ui.emitted.findData(200_000))
        column, field = self.root / "col", self.root / "field.npz"
        ui.set_inputs(column, field)
        self.assertTrue(ui.emitted.isHidden())
        self.assertFalse(ui.emitted.isEnabled())
        self.assertNotIn("--emitted", ui.arguments())
        ui.start()
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("column reused", ui.status.text())
        self.assertEqual(ui.flow.values[0].text(), "100,000")
        ui.set_inputs(field=field)
        self.assertTrue(ui.emitted.isEnabled())
        self.assertFalse(ui.emitted.isHidden())
        self.assertEqual(ui.arguments(), ["--emitted", "200000", "--field", str(field)])

    def test_two_mesh_profiles_preserve_current_selection(self):
        for target in (480.0, 1600.0):
            self.ui.dispersion.setCurrentIndex(self.ui.paired_indices[target])
            self.assertEqual(self.ui.arguments(), ["--dispersion", str(target), "--paired"])
            self.assertIn("locked 3D mesh", self.ui.intro.text())
            self.ui.dispersion.setCurrentIndex(0)
            self.load.return_value[0].update(paired=True, target_um_ev=target)
            self.assertTrue(self.ui.open_result(self.root))
            self.assertIn("Fixed currents", self.ui.status.text())
            self.assertEqual(self.ui.arguments(), ["--dispersion", str(target), "--paired"])
            self.ui.dispersion.setCurrentIndex(self.ui.dispersion.findData(target))
            self.assertNotIn("--paired", self.ui.arguments())

    def test_retuned_zero_loss_uses_installed_gain_and_preserves_manual_settings(self):
        from temsim.fem import eels_stable

        with patch.multiple(eels_stable, HIGH_GAIN=9600, GUARD_UM=31, CENTRE_LOSS_EV=-0.15):
            ui = eels_column.EELSColumnDialog()
        self.addCleanup(ui.close)
        ui.slit.click()
        ui.centre.setValue(15.5)
        ui.width.setValue(2.75)
        ui.left_trim.setValue(-0.1)
        manual = ui.arguments()
        ui.dispersion.setCurrentIndex(ui.stable_indices[9600])
        expected = ["--dispersion", "9600.0", "--stable-focus"]
        self.assertEqual(ui.arguments(), expected)
        self.assertFalse(ui.slit.isEnabled())
        self.assertIn("31 µm guard", ui.intro.text())
        self.assertIn("-0.15 eV at strip centre", ui.intro.text())
        report, packet = self.load.return_value
        packet["loss_axis_ev"] = (np.arange(len(packet["counts"])) - 30) * 0.03
        packet["readout_e"][:] = 0
        packet["readout_e"][[25, 30, 35, 42]] = [5, 10, 6, 6]
        packet["calibrated"] = np.arange(len(packet["counts"])) < 42
        report.update(
            stable_focus=True, target_um_ev=9600, guard_gap_mm=0.031, slit_gap_um=31.0,
            strip_centre_loss_ev=-0.15, measurement={"half_span_ev": 0.3},
        )
        self.assertTrue(ui.open_result(self.root, fresh=True))
        self.assertIn("Retuned focus", ui.status.text())
        self.assertIn("Strip centre -0.15 eV", ui.metrics.text())
        self.assertIn(("Strip centre", -0.15), ui.spectrum.landmarks)
        self.assertIn("span at half maximum 0.3 eV", ui.spectrum.readout.text())
        self.assertIn("outermost", ui.spectrum.readout.toolTip())
        np.testing.assert_allclose(ui.spectrum.zero.viewRange()[0], [-0.5, 0.33])
        np.testing.assert_allclose(ui.spectrum.half_line.xData, [-0.15, 0.15])
        np.testing.assert_allclose(ui.spectrum.half_line.yData, [5, 5])
        ui.spectrum.view.setCurrentIndex(2)
        np.testing.assert_array_equal(ui.spectrum.half_line.xData, [25, 35])
        ui.spectrum.noisy.click()
        self.assertFalse(ui.spectrum.half_line.isVisible())
        report["strip_centre_loss_ev"] = -0.2
        self.assertFalse(ui.open_result(self.root, fresh=True))
        report["strip_centre_loss_ev"] = -0.15
        report["stable_focus"] = False
        self.assertFalse(ui.open_result(self.root, fresh=True))
        report.update(stable_focus=True, guard_gap_mm=0.022)
        self.assertFalse(ui.open_result(self.root, fresh=True))
        ui.dispersion.setCurrentIndex(0)
        self.assertEqual(ui.arguments(), manual)
        self.assertTrue(ui.slit.isEnabled())
        report.update(guard_gap_mm=0.031, strip_centre_loss_ev=-0.17, measurement={"half_span_ev": None})
        self.assertTrue(ui.open_result(self.root))
        self.assertIn("Strip centre -0.17 eV", ui.metrics.text())
        self.assertEqual(ui.arguments(), expected)
        self.assertNotIn("span at half maximum", ui.spectrum.readout.text())
        self.assertFalse(ui.spectrum.readout.toolTip())
        self.assertIsNone(ui.spectrum.half_line)

    def test_retuned_si_profiles_apply_band_and_replay_recorded_trims(self):
        from temsim.fem.eels_stable import BAND_TRIM_UM

        ui = self.ui
        ui.dispersion.setCurrentIndex(ui.stable_indices[480])
        survey = ["--dispersion", "480.0", "--stable-focus"]
        self.assertEqual(ui.arguments(), survey)
        self.assertIn("400 µm guard", ui.intro.text())
        report, _ = self.load.return_value
        report.update(stable_focus=True, target_um_ev=480.0, guard_gap_mm=0.4, slit_gap_um=400.0)
        self.assertTrue(ui.open_result(self.root, fresh=True))
        ui.dispersion.setCurrentIndex(ui.stable_band_index)
        self.assertTrue(ui.slit.isChecked())
        for control in (ui.slit, ui.width, ui.centre):
            self.assertFalse(control.isEnabled())
        self.assertTrue(ui.left_trim.isEnabled() and ui.right_trim.isEnabled())
        band = survey + ["--slit-ev", "3.2", "--centre-ev", "16.7", "--blade-trim-um"]
        preset = band + [str(float(value)) for value in BAND_TRIM_UM]
        self.assertEqual(ui.arguments(), preset)
        ui.left_trim.setValue(0.0)
        ui.right_trim.setValue(0.0)
        self.assertEqual(ui.arguments(), band + ["0.0", "0.0"])
        ui.left_trim.setValue(0.19)
        ui.right_trim.setValue(-0.05)
        ui.start()
        edited = band + ["0.19", "-0.05"]
        self.assertEqual(self.launch.call_args.args[1][4:], edited)
        report.update(
            slit_ev=3.2, centre_ev=16.7, guard_gap_mm=None, slit_gap_um=16.0, blade_trim_um=[0.19, -0.05],
        )
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        ui.dispersion.setCurrentIndex(0)
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.arguments(), edited)
        ui.trim_reset.click()
        self.assertEqual(ui.arguments(), preset)
        self.assertIsNone(ui.output)
        ui.dispersion.setCurrentIndex(ui.stable_indices[480])
        self.assertEqual(ui.arguments(), survey)
        self.assertTrue(ui.blades.isHidden())

    def test_zero_loss_dispersion_and_survey_guards(self):
        ui = self.ui
        self.assertEqual(ui.dispersion.currentData(), 240.0)
        ui.dispersion.setCurrentIndex(ui.dispersion.findData(480.0))
        self.assertIn("400 µm guard", ui.intro.text())
        ui.dispersion.setCurrentIndex(ui.dispersion.findData(1600.0))
        self.assertIn("160 µm guard", ui.intro.text())
        self.assertIn("±9 eV", ui.intro.text())
        ui.slit.click()
        self.assertNotIn("guard", ui.intro.text())
        self.assertIn("--slit-ev", ui.arguments())
        ui.slit.click()
        ui.emitted.setCurrentIndex(ui.emitted.findData(200_000))
        ui.start()
        self.assertEqual(self.launch.call_args.args[1][4:], ["--emitted", "200000", "--dispersion", "1600.0"])
        report, packet = self.load.return_value
        report["column"]["emitted"] = 200_000
        report.update(target_um_ev=1600.0, guard_gap_mm=0.16, slit_gap_um=160.0)
        packet["loss_axis_ev"] = np.linspace(-8.9, 8.9, len(packet["counts"]))
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        self.assertIn("Survey guard 160 µm", ui.metrics.text())
        bounds = ui.spectrum.plot.viewRange()[0]
        self.assertLessEqual(bounds[0], -8.9)
        self.assertGreaterEqual(bounds[1], 8.9)
        ui.dispersion.setCurrentIndex(0)
        self.assertIsNone(ui.output)
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.dispersion.currentData(), 1600.0)

    def test_high_dispersion_400k_emission_and_guard(self):
        ui = self.ui
        ui.emitted.setCurrentIndex(ui.emitted.findData(400_000))
        ui.dispersion.setCurrentIndex(ui.dispersion.findData(4800.0))
        self.assertIn("±3.05 eV", ui.intro.text())
        self.assertIn("50 µm guard", ui.intro.text())
        self.assertIn("50 µm guard", ui.dispersion.toolTip())
        self.assertIn("Fixed mesh", ui.mesh.text())
        ui.start()
        self.assertEqual(self.launch.call_args.args[1][4:], ["--emitted", "400000", "--dispersion", "4800.0"])
        report, packet = self.load.return_value
        report["column"]["emitted"] = 400_000
        report.update(target_um_ev=4800.0, guard_gap_mm=0.05, slit_gap_um=50.0)
        packet["loss_axis_ev"] = np.linspace(-2.985, 2.985, len(packet["counts"]))
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        self.assertEqual(ui.flow.values[0].text(), "400,000")
        self.assertIn("Survey guard 50 µm", ui.metrics.text())
        self.assertTrue(ui.spectrum.zero_loss_strip)
        self.assertTrue(ui.spectrum.detail.isHidden())
        ui.emitted.setCurrentIndex(0)
        ui.dispersion.setCurrentIndex(0)
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.emitted.currentData(), 400_000)
        self.assertEqual(ui.dispersion.currentData(), 4800.0)
        ui.slit.click()
        self.assertNotIn("guard", ui.intro.text())
        ui.width.setValue(0.5)
        self.assertEqual(ui.arguments()[-4:], ["--slit-ev", "0.5", "--centre-ev", "0.0"])

    def test_native_zero_loss_survey_has_a_distinct_detail_and_22_um_guard(self):
        ui = self.ui
        ui.emitted.setCurrentIndex(ui.emitted.findData(524_288))
        ui.dispersion.setCurrentIndex(ui.dispersion.findData(12000.0))
        self.assertIn("±1.1 eV", ui.intro.text())
        self.assertIn("22 µm guard", ui.intro.text())
        self.assertIn("22 µm guard", ui.dispersion.toolTip())
        ui.start()
        self.assertEqual(
            self.launch.call_args.args[1][4:], ["--emitted", "524288", "--dispersion", "12000.0"]
        )
        report, packet = self.load.return_value
        report["column"]["emitted"] = 524_288
        report.update(target_um_ev=12000.0, guard_gap_mm=0.022, slit_gap_um=22.0)
        packet["loss_axis_ev"] = np.linspace(-1.1, 1.1, len(packet["counts"]))
        report["sensor"]["peak_ev"] = 0.1
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        self.assertIn("Survey guard 22 µm", ui.metrics.text())
        np.testing.assert_allclose(ui.spectrum.zero.viewRange()[0], [-0.4, 0.6])
        self.assertTrue(ui.spectrum.detail.isHidden())
        ui.dispersion.setCurrentIndex(0)
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.dispersion.currentData(), 12000.0)
        del report["guard_gap_mm"]
        self.assertFalse(ui.open_result(self.root, fresh=True))

    def test_independent_blade_trims_apply_only_with_the_band_selected(self):
        ui = self.ui
        self.assertTrue(ui.blades.isHidden())
        for box in (ui.left_trim, ui.right_trim):
            self.assertFalse(box.isEnabled())
            self.assertEqual((box.minimum(), box.maximum(), box.singleStep()), (-1.0, 1.0, 0.01))
            self.assertEqual(box.value(), 0.0)
        ui.slit.click()
        self.assertFalse(ui.blades.isHidden())
        self.assertTrue(ui.left_trim.isEnabled() and ui.right_trim.isEnabled())
        self.assertNotIn("--blade-trim-um", ui.arguments())
        ui.left_trim.setValue(-0.34)
        self.assertEqual(ui.arguments()[-3:], ["--blade-trim-um", "-0.34", "0.0"])
        ui.right_trim.setValue(0.21)
        ui.slit.click()
        self.assertNotIn("--blade-trim-um", ui.arguments())
        ui.slit.click()
        ui.start()
        self.assertEqual(
            self.launch.call_args.args[1][4:],
            ["--slit-ev", "1.0", "--centre-ev", "0.0", "--blade-trim-um", "-0.34", "0.21"],
        )
        self.assertFalse(ui.left_trim.isEnabled())
        report, _ = self.load.return_value
        report.update(slit_ev=1.0, blade_trim_um=[0.21, -0.34])
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("does not match", ui.intro.text())
        report["blade_trim_um"] = [-0.34, 0.21]
        ui.start()
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        self.assertIn("L -0.34 µm / R +0.21 µm", ui.metrics.text())
        ui.trim_reset.click()
        self.assertIsNone(ui.output)
        self.assertNotIn("--blade-trim-um", ui.arguments())
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual(ui.arguments()[-3:], ["--blade-trim-um", "-0.34", "0.21"])
        del report["blade_trim_um"]
        self.assertTrue(ui.open_result(self.root))
        self.assertEqual((ui.left_trim.value(), ui.right_trim.value()), (0.0, 0.0))
        self.assertNotIn("--blade-trim-um", ui.arguments())

    def test_mesh_is_read_only_and_reuse_cannot_override_the_lock(self):
        ui = self.ui
        self.assertIsInstance(ui.mesh, QLabel)
        self.assertIn("Fixed mesh", ui.mesh.text())
        self.assertIn("1249 × 321", ui.mesh.text())
        self.assertIn("4096/span", ui.mesh.text())
        self.assertIn("fixed 3D mesh", ui.field_button.toolTip())
        for field in (None, self.root / "cached.npz"):
            ui.set_inputs(field=field)
            self.assertIn("fixed 3D mesh", ui.field_button.toolTip())
            self.assertNotIn("--scale", ui.arguments())
            self.assertNotIn("--section-scale", ui.arguments())
            report, _ = self.load.return_value
            for key in FIXED_METADATA:
                with self.subTest(reuse=field is not None, key=key):
                    report["field"] = dict(FIXED_METADATA, residual=1.0e-8)
                    del report["field"][key]
                    self.assertFalse(ui.open_result(self.root, fresh=True))
                    self.assertIsNone(ui.output)
                    self.assertIn("fixed 3D mesh", ui.intro.text())
            report["field"] = dict(FIXED_METADATA, residual=1.0e-8, subdivisions=2048)
            self.assertFalse(ui.open_result(self.root, fresh=True))
            report["field"]["subdivisions"] = 4096
            self.assertTrue(ui.open_result(self.root, fresh=True))
            with patch.dict(report["column"]["illumination_mesh"], mesh_id="unverified"):
                self.assertFalse(ui.open_result(self.root, fresh=True))
                self.assertTrue(ui.open_result(self.root))
                self.assertIn("Historical column", ui.status.text())

    def test_historical_mesh_shows_its_own_counts_and_never_sets_the_next_mesh(self):
        ui = self.ui
        report, _ = self.load.return_value
        report["field"] = dict(elements=12345, nodes=5678, residual=1.0e-8)
        self.assertTrue(ui.open_result(self.root))
        self.assertIn("Reference mesh", ui.mesh.text())
        self.assertIn("12,345 elements", ui.mesh.text())
        self.assertNotIn("4096", ui.mesh.text())
        report["field"].update(transverse_nodes=723, observation_planes=157, subdivisions=2048)
        self.assertTrue(ui.open_result(self.root))
        self.assertIn("723 × 157", ui.mesh.text())
        self.assertIn("2048/span", ui.mesh.text())
        ui.start()
        self.assertIn("1249 × 321", ui.mesh.text())
        self.assertIn("4096/span", ui.mesh.text())
        self.assertEqual(self.launch.call_args.args[1][4:], [])
        ui._finished(0, QProcess.NormalExit)
        self.assertIsNone(ui.output)
        self.assertIn("fixed 3D mesh", ui.intro.text())

    def test_submit_then_cancel_and_verify_slit_request(self):
        ui = self.ui
        self.assertEqual(ui.arguments(), [])
        ui.dispersion.setCurrentIndex(1)
        self.assertEqual(ui.arguments(), ["--dispersion", "65.0"])
        ui.dispersion.setCurrentIndex(2)
        self.assertEqual(ui.arguments(), ["--dispersion", "480.0"])
        ui.dispersion.setCurrentIndex(0)
        ui.set_inputs(self.root / "col", self.root / "field.npz")
        self.assertIn("Fixed mesh", ui.mesh.text())
        ui.slit.click()
        ui.centre.setValue(16.7)
        ui.width.setValue(2.2)
        ui.start()
        launch, argv = self.launch.call_args.args
        self.assertEqual(launch, sys.executable)
        self.assertEqual(
            argv[:4], ["-u", "-m", "tools.nanoprobe_total_field.eels_joint", str(ui.destination)]
        )
        self.assertEqual(
            argv[4:],
            [
                "--slit-ev",
                "2.2",
                "--centre-ev",
                "16.7",
                "--column",
                str(self.root / "col"),
                "--field",
                str(self.root / "field.npz"),
            ],
        )
        self.assertFalse(ui.controls.isEnabled())
        ui.cancel_run()
        ui._finished(0, QProcess.NormalExit)
        self.assertIsNone(ui.output)
        self.load.assert_not_called()
        ui.start()
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("does not match", ui.intro.text())
        self.assertIsNone(ui.output)
        ui.set_inputs()
        ui.slit.click()
        ui.start()
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("Completed trace", ui.status.text())
        self.assertIsNotNone(ui.output)
