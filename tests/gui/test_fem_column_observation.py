"""Receiver lifetime during holder, projector and method changes."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication

from temsim.gui import fem_column_observation as view


class LiveReceiverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(view, "application_cache_root", return_value=self.root))
        self.start = self.enterContext(patch.object(QProcess, "start"))
        self.read = self.enterContext(patch.object(view, "read", return_value=({"ok": True}, "hits")))
        self.receipt = dict(illumination_mode="nano_probe", calibration=dict(mode="diffraction"),
                            geometry=dict(detector="flu_screen"))
        self.state = view.ColumnObservation()
        self.addCleanup(self.state.reset)

    def update_now(self):
        self.assertTrue(self.state._timer.isActive())
        self.state._timer.stop()
        self.state._observe()

    def test_only_current_specimen_can_publish_and_reuse_is_bound_to_projection(self):
        state = self.state
        state.bind("profile", self.root, self.root, self.receipt)
        self.update_now()
        vacuum = state.worker
        state.set_holder(True, 4., 33)
        self.update_now()
        args = self.start.call_args.args[1]
        self.assertIn("amorphous_carbon", args)
        self.assertNotIn("--target", args)
        self.assertNotIn("--controls", args)
        carbon = state.worker
        vacuum.finished.emit(0, QProcess.NormalExit)
        self.read.assert_not_called()
        self.assertIs(state.worker, carbon)
        carbon.finished.emit(0, QProcess.NormalExit)
        self.assertEqual(state.image, "hits")
        output = state.output
        state.set_holder(False, 4., 33)
        self.assertIsNone(state.image)
        self.update_now()
        state.worker.finished.emit(0, QProcess.NormalExit)
        self.assertNotEqual(state.output, output)
        state.set_holder(True, 4., 33)
        self.update_now()
        self.assertEqual(state.output, output)
        self.assertEqual(self.start.call_count, 3)
        state.bind("profile", self.root, self.root/"new", self.receipt)
        self.assertIsNone(state.image)
        self.update_now()
        self.assertEqual(self.start.call_count, 4)
        state.reset()
        self.assertIsNone(state.worker)
        self.assertIsNone(state.image)

    def test_readout_and_projection_are_independent_of_the_holder(self):
        state = self.state
        state.set_holder(True, 5., 991)
        state.bind("profile", self.root, self.root, self.receipt)
        self.update_now()
        old = state.worker
        beam = state.beam
        state.set_receiver("df")
        self.assertIs(state.beam, beam)
        self.assertIsNone(state.image)
        self.update_now()
        args = self.start.call_args.args[1]
        self.assertEqual(args[args.index("--receiver")+1], "df")
        old.finished.emit(0, QProcess.NormalExit)
        self.read.assert_not_called()
        state.worker.finished.emit(0, QProcess.NormalExit)
        self.assertEqual(self.read.call_args.kwargs["receiver"], "df")
        state.bind("profile", self.root, self.root/"image", dict(self.receipt, calibration=dict(mode="imaging")))
        self.assertEqual(state.receiver, "df")
        self.assertIsNone(state.image)
        self.assertTrue(state._timer.isActive())
        self.assertEqual(state.specimen, dict(specimen="amorphous_carbon", thickness_nm=5., seed=991))
        self.update_now()
        self.assertEqual(self.start.call_count, 3)
        self.assertEqual(self.start.call_args.args[1][-1], "991")
        state.set_receiver("camera")
        self.update_now()
        self.assertEqual(self.start.call_count, 4)

    def test_selecting_the_foil_before_calibration_and_switching_to_other_receivers(self):
        state = self.state
        state.set_holder(True, 5., 79)
        self.assertFalse(state._timer.isActive())
        state.bind("profile", self.root, self.root, self.receipt)
        self.update_now()
        self.assertIn("amorphous_carbon", self.start.call_args.args[1])
        old = state.worker
        for change in (dict(geometry=dict(detector="haadf")), dict(illumination_mode="micro_probe"),
                       dict(calibration=dict(mode="unknown"))):
            state.bind("profile", self.root, self.root, dict(self.receipt, **change))
            self.assertIsNone(state.beam)
            self.assertIsNone(state.image)
            self.assertFalse(state._timer.isActive())
        old.finished.emit(0, QProcess.NormalExit)
        self.read.assert_not_called()
