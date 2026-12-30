"""Fresh calibration, spectrum channel identity and worker lifecycle in the FEM dialog."""

import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication

from temsim.gui import fem_eels


def calibration(settings):
    """Small synthetic fixture with unequal counts and reversed channel order."""
    meta = dict(
        settings,
        status="PASS",
        reason="Resolved test lines",
        prism_current_a=1.2,
        prism_field_mt=15.0,
        dispersion_um_ev=30.0,
        slit_um_ev=2.0,
        ev_per_pixel=0.25,
        separation_px=40.0,
        slit_gap_um=8.0,
        slit_centre_mm=0.012,
        slit_s_mm=200.0,
        stations=[[0.0, "Entrance"], [100.0, "Prism"], [200.0, "Slit"], [300.0, "Detector"]],
    )
    n = meta.pop("count")
    slit = meta["slit_ev"] is not None
    if slit:
        meta.update(status="SELECTED", reason="Slit transmitted the middle class", separation_px=None)
    counts = np.zeros(2048, dtype=np.int64)
    means = [1000, 960, 920]
    meta["lines"] = []
    for i, pixel in enumerate(means):
        hits = (i + 1) * 11 if not slit or i == 1 else 0
        counts[pixel] = hits
        meta["lines"].append(
            dict(
                loss_ev=10 * i,
                emitted=n // 3,
                detected=hits,
                mean_px=pixel if hits else None,
                fwhm_ev=0.3 if hits else None,
                purity=1.0 if hits else None,
            )
        )
    meta.update(
        emitted=n, entered=n, at_slit=n, passed_slit=n // 3 if slit else n, detected=int(counts.sum())
    )
    xy = np.ones((3, 4, 2))
    xy[1, 1:, 0] = 0.0
    xy[2, 1:, 0] = -1.0
    xy[0, 3, :] = np.nan
    hits = np.repeat(np.arange(len(counts)), counts)
    pixels = np.r_[hits, np.full(n - len(hits), -1)]
    return meta, dict(
        loss_axis_ev=(1000.0 - np.arange(2048)) * 0.25,
        counts=counts,
        pixel=pixels,
        slit_x_mm=np.linspace(0.002, 0.022, n),
        xy_mm=xy,
        s_mm=np.arange(4) * 100.0,
        line=np.arange(3),
        field_x_mm=np.linspace(-90.0, 90.0, 7),
        field_y_mm=np.linspace(-80.0, 80.0, 5),
        field_mt=np.arange(35).reshape(5, 7).astype(float),
    )


class EELSCalibrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(fem_eels, "application_cache_root", return_value=self.root))
        self.load = self.enterContext(patch.object(fem_eels, "_load"))
        self.ui = fem_eels.EELSFEMDialog()
        self.addCleanup(self.ui.close)
        self.launch = self.enterContext(patch.object(self.ui.process, "start"))

    def test_independent_entry_points_do_not_reuse_classical_results_or_require_projector(self):
        from temsim.gui.energy_filter_outputs import EnergyFilterOutputsView
        from temsim.gui.joint_fem_page import JointFEMPage

        for page in (JointFEMPage(), EnergyFilterOutputsView()):
            self.addCleanup(page.close)
            with patch.object(fem_eels, "EELSFEMDialog") as dialog:
                page.eels_fem.click()
                dialog.assert_called_once_with(page)
                dialog.return_value.exec.assert_called_once()
        self.load.assert_not_called()
        self.launch.assert_not_called()

    def test_settings_reach_fresh_worker_and_cancel_ignores_late_results(self):
        ui = self.ui
        self.assertIsNone(ui.output)
        self.assertFalse(ui.centre.isEnabled())
        self.assertNotIn("--centre-ev", ui.arguments())
        self.assertNotIn("--slit-ev", ui.arguments())
        ui.inputs["voltage_kv"].setValue(200)
        ui.inputs["source_sigma_um"].setValue(0.7)
        ui.inputs["angle_mrad"].setValue(0.5)
        ui.inputs["source_fwhm_ev"].setValue(0.4)
        ui.inputs["count"].setValue(600)
        ui.spacing.setValue(5.0)
        ui.refine.click()
        ui.slit.click()
        ui.width.setValue(2.0)
        ui.centre.setValue(5.0)
        ui.run.click()
        self.assertFalse(ui.controls.isEnabled())
        self.assertFalse(ui.run.isEnabled())
        launch, argv = self.launch.call_args.args
        self.assertEqual(launch, sys.executable)
        self.assertEqual(argv[:4], ["-u", "-m", "tools.nanoprobe_total_field.eels_fem", str(ui.destination)])
        self.assertEqual(ui.destination.parent, self.root)
        for flag, value in (
            ("voltage-kv", 200),
            ("count", 600),
            ("angle-mrad", 0.5),
            ("source-sigma-um", 0.7),
            ("source-fwhm-ev", 0.4),
            ("spacing-ev", 5),
            ("centre-ev", 5),
            ("slit-ev", 2),
        ):
            self.assertEqual(float(argv[argv.index("--" + flag) + 1]), value)
        self.assertIn("--refine", argv)
        original = ui.destination
        ui.cancel.click()
        ui._finished(0, QProcess.NormalExit)
        self.load.assert_not_called()
        self.assertTrue(ui.run.isEnabled())
        ui.start()
        self.assertNotEqual(ui.destination, original)
        ui._error(QProcess.FailedToStart)
        self.assertTrue(ui.run.isEnabled())
        self.assertIsNone(ui.output)

    def test_actual_spectrum_reversal_changes_axis_without_changing_detector_identity(self):
        ui = self.ui
        report, arrays = calibration(ui.settings())
        self.load.return_value = report, arrays
        ui.run.click()
        directory = ui.destination
        ui._finished(0, QProcess.NormalExit)
        self.assertEqual(ui.output, directory)
        self.assertEqual(ui.pages.currentWidget(), ui.tabs)
        self.assertIn("PASS", ui.status.text())
        spectrum = ui.spectrum
        x, y = spectrum.plot.listDataItems()[0].getData()
        self.assertTrue(np.all(np.diff(x) > 0))
        np.testing.assert_array_equal(y, arrays["counts"][::-1])
        spectrum.axis.setCurrentIndex(1)
        x, y = spectrum.plot.listDataItems()[0].getData()
        np.testing.assert_array_equal((x[:-1] + x[1:]) / 2, np.arange(2048))
        np.testing.assert_array_equal(y, arrays["counts"])
        self.assertEqual(spectrum.table.item(0, 4).text(), "1000.000")
        self.assertEqual(spectrum.table.item(2, 2).text(), "33")
        np.testing.assert_array_equal(ui.prism.image.image, arrays["field_mt"])
        self.assertGreater(len(ui.prism.outlines), 1)
        self.assertEqual(len(ui.transfer.plots[0].listDataItems()), 3)
        self.load.assert_called_once_with(directory)
        ui.spacing.setValue(4.0)
        self.assertIsNone(ui.output)
        self.assertFalse(ui.folder.isEnabled())
        self.assertEqual(ui.pages.currentWidget(), ui.hint)
        ui._show_result(directory)
        self.assertIsNone(ui.output)

    def imported(self, n=300):
        path = self.root / "entrance data.npz"
        np.savez(path, entrance=np.zeros((n, 4)), energy_ev=np.full(n, 300000.0))
        report, arrays = calibration(dict(self.ui.settings(), count=300))
        arrays["line"][:] = 0
        arrays["field_y_mm"][2] = 1.0e-14
        if n == 1:
            arrays.update(
                pixel=np.array([-1]),
                slit_x_mm=np.array([np.nan]),
                xy_mm=arrays["xy_mm"][:1],
                line=arrays["line"][:1],
            )
            arrays["counts"].fill(0)
            report.update(emitted=1, entered=0, at_slit=0, passed_slit=0, detected=0, separation_px=None)
        peaks = [
            dict(channel=i, height=arrays["counts"][i], fwhm_ev=0.25, loss_ev=arrays["loss_axis_ev"][i])
            for i in np.flatnonzero(arrays["counts"])
        ]
        report.update(
            entrance_name=path.name,
            entrance_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
            lines=[],
            spacing_ev=None,
            source_fwhm_ev=None,
            source_sigma_um=None,
            angle_mrad=None,
            status="MEASURED" if peaks else "INCOMPLETE",
            reason="Measured peaks" if peaks else "No hits",
            peaks=peaks,
            valley_ratios=[0.0] * (len(peaks) - 1),
        )
        self.load.return_value = report, arrays
        return path

    def test_import_uses_detector_peaks_only_and_reset_restores_calibration(self):
        ui = self.ui
        ui.spacing.setValue(4.0)
        path = self.imported()
        with patch.object(fem_eels.QFileDialog, "getOpenFileName", return_value=(str(path), "")):
            ui.browse.click()
        self.assertTrue(ui.spacing.isHidden())
        self.assertFalse(ui.inputs["voltage_kv"].isHidden())
        ui.run.click()
        self.assertFalse(ui.reset.isEnabled())
        argv = self.launch.call_args.args[1]
        self.assertEqual(argv[argv.index("--entrance") + 1], str(path))
        for flag in ("--count", "--spacing-ev", "--angle-mrad", "--source-fwhm-ev", "--source-sigma-um"):
            self.assertNotIn(flag, argv)
        ui._finished(0, QProcess.NormalExit)
        self.assertIn("MEASURED", ui.status.text())
        self.assertNotIn("PASS", ui.status.text())
        self.assertEqual(ui.spectrum.table.columnCount(), 5)
        self.assertEqual(ui.spectrum.table.item(0, 0).text(), "920")
        self.assertEqual(ui.spectrum.table.item(0, 2).text(), "33")
        self.assertTrue(all(item.isHidden() and not item.text() for item in ui.transfer.legend))
        self.assertEqual(len(ui.transfer.plots[0].listDataItems()), 1)
        self.assertIn("Y = 0 mm", ui.prism.profile.getPlotItem().titleLabel.text)
        path.write_bytes(b"changed")
        ui._show_result(self.root)
        self.assertIsNone(ui.output)
        self.assertIn("does not match", ui.status.text())
        ui.reset.click()
        self.assertFalse(ui.spacing.isHidden())
        self.assertEqual(ui.spacing.value(), 4.0)
        self.assertNotIn("--entrance", ui.arguments())
        self.load.return_value = calibration(ui.settings())
        ui._show_result(self.root)
        self.assertEqual(ui.spectrum.table.columnCount(), 7)
        self.assertIn("PASS", ui.status.text())

    def test_import_one_electron_no_channel_hits_and_no_false_acceptance(self):
        ui = self.ui
        ui.refine.click()
        ui.slit.click()
        ui.set_entrance(self.imported(n=1))
        for flag in ("--voltage-kv", "--refine", "--slit-ev", "--centre-ev"):
            self.assertIn(flag, ui.arguments())
        ui._show_result(self.root)
        self.assertIn("INCOMPLETE", ui.status.text())
        self.assertEqual(ui.output, self.root)
        self.assertTrue(ui.spectrum.table.isHidden())
        self.assertIn("No electrons", ui.spectrum.note.text())
        self.load.return_value[0].update(status="PASS")
        ui._show_result(self.root)
        self.assertIsNone(ui.output)

    def test_slit_with_absent_lines_and_unresolved_mixed_run_are_distinct(self):
        ui = self.ui
        ui.slit.click()
        self.load.return_value = calibration(ui.settings())
        ui._show_result(self.root)
        self.assertIn("SELECTED", ui.status.text())
        self.assertIn("Blade gap 8", ui.details.text())
        self.assertIn("8 to 16", ui.slit_view.summary.text())
        self.assertEqual(ui.slit_view.incident.sum(), 30000)
        self.assertEqual(ui.slit_view.detected.sum(), 22)
        self.assertEqual(ui.spectrum.table.item(0, 4).text(), "—")
        self.assertEqual(ui.spectrum.table.item(1, 4).text(), "960.000")
        ui.slit.click()
        report, arrays = calibration(ui.settings())
        report.update(status="FAIL", reason="Unresolved")
        self.load.return_value = report, arrays
        ui._show_result(self.root)
        self.assertIn("FAIL", ui.status.text())
        self.assertTrue(ui.folder.isEnabled())
        arrays["counts"][100] += 1
        ui._show_result(self.root)
        self.assertIsNone(ui.output)
        self.assertEqual(ui.pages.currentWidget(), ui.hint)
        self.assertFalse(ui.folder.isEnabled())
