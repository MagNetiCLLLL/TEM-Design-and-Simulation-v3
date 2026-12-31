"""A FEM scan never selects its own specimen, camera or projector."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication

from temsim.gui.fem_column_observation import ColumnObservation
from temsim.gui.fem_column_scan import ColumnScanPanel


class ScanPanelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch("temsim.gui.fem_column_scan.application_cache_root", return_value=self.root))
        self.launch = self.enterContext(patch.object(QProcess, "start"))
        self.obs = ColumnObservation()
        self.addCleanup(self.obs.reset)
        self.panel = ColumnScanPanel(self.obs)
        self.addCleanup(self.panel.close)
        self.addCleanup(self.panel.cancel)
        self.obs.set_holder(True, 5., 104)
        self.panel.step.setValue(.035)
        self.panel.ny.setValue(2)
        self.panel.x.setValue(-.05)

    def bind(self, mode):
        receipt = dict(illumination_mode="nano_probe", geometry=dict(detector="camera"), path_sha256=mode,
                       calibration=dict(mode=mode))
        self.obs.bind("manifest", self.root/"trial", self.root/"projection", receipt)
        self.obs._timer.stop()

    def test_scanning_preserves_command_source_and_receiver_during_mode_switch(self):
        self.assertFalse(self.panel.run.isEnabled())
        self.obs.set_receiver("df")
        self.bind("diffraction")
        self.assertTrue(self.panel.run.isEnabled())
        self.panel.run.click()
        first = self.panel.worker
        self.assertIsNotNone(first)
        first_args = self.launch.call_args.args[1]
        self.assertNotIn("--mode", first_args)
        self.assertNotIn("--target", first_args)
        self.bind("imaging")
        self.assertIsNone(self.panel.worker)
        self.assertTrue(self.panel.run.isEnabled())
        self.panel.run.click()
        last = self.panel.worker
        args = self.launch.call_args.args[1]
        for flag, value in [("--receiver", "df"), ("--specimen", "amorphous_carbon"), ("--seed", "104"),
                            ("--step-nm", "0.035"), ("--ny", "2"), ("--x-nm", "-0.05")]:
            self.assertEqual(first_args[first_args.index(flag)+1], value)
            self.assertEqual(args[args.index(flag)+1], value)
        self.assertEqual(args[args.index("--projection-sha256")+1], "imaging")
        first.finished.emit(0, QProcess.NormalExit)
        self.assertIs(self.panel.worker, last)
        self.obs.set_receiver("camera")
        self.assertIsNone(self.panel.worker)
        self.assertEqual(self.panel.step.value(), .035)
        self.assertTrue(self.obs.inserted)
        self.panel.run.click()
        self.assertIn("camera", self.launch.call_args.args[1])
        self.obs.set_holder(False, 5., 104)
        self.assertIsNone(self.panel.worker)
        self.assertEqual(self.obs.receiver, "camera")

    def test_failed_receiver_never_falls_back_to_another_plane(self):
        self.bind("imaging")
        receipt = self.obs.beam[3]
        receipt["readout_errors"] = {"df": "No DF transfer here."}
        self.obs.set_receiver("df")
        self.obs._timer.stop()
        self.assertFalse(self.panel.run.isEnabled())
        self.assertEqual(self.panel.status.text(), "No DF transfer here.")
        self.assertEqual(self.obs.receiver, "df")
        self.assertEqual(self.panel.step.value(), .035)
        self.obs.set_receiver("camera")
        self.obs._timer.stop()
        self.assertTrue(self.panel.run.isEnabled())
        self.assertIs(self.obs.beam[3], receipt)

    def test_frame_inspection_does_not_change_current_exposure(self):
        self.bind("imaging")
        panel = self.panel
        panel.run.click()
        grid = panel._bound["grid"]
        row = dict(counts=dict(detected=777), current_A=[1.e-6, -1.e-6, 1.e-6, -1.e-6],
                   shift_nm=[0., .05], detected_pA=7.8, folder="point", observation_sha256="sha")
        data = dict(grid=grid, points=[dict(row, index=i) for i in range(grid["nx"]*grid["ny"])],
                    detector="flu_screen", specimen=self.obs.specimen)
        with patch("temsim.gui.fem_column_scan.read_scan", return_value=data):
            panel.worker.finished.emit(0, QProcess.NormalExit)
        self.assertEqual(panel.table.item(0, 1).text(), "777")
        self.assertTrue(panel.frame.isEnabled())
        recorded = dict(detector="flu_screen", specimen=self.obs.specimen, length_mm=None, mode="imaging",
                        magnification=50000., z_mm=3300., psf_yx_mm=None)
        with patch("temsim.fem.ronchigram.digest", return_value="sha"), \
                patch("temsim.fem.column_receiver.read", return_value=(recorded, None)) as read, \
                patch("temsim.gui.fem_column_scan.QDialog.exec") as show:
            panel.frame.click()
            show.assert_called_once()
            read.assert_called_once_with(panel.output/"point", self.obs.beam[3], self.obs.specimen,
                                         receiver="flu_screen", scan_nm=[0., .05])
        self.assertIsNone(self.obs.record)
        self.assertEqual(self.obs.beam[3]["calibration"]["mode"], "imaging")
        self.obs.reset()
        self.assertIsNone(panel.output)
        self.assertFalse(panel.frame.isEnabled())
        self.assertEqual(panel.table.rowCount(), 0)
