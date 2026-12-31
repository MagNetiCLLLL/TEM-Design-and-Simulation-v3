"""Single-electron jobs must own the current column, not a reference or an old result."""

import hashlib
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication

from temsim.gui.main_window import MainWindow
from temsim.gui.single_electron_rays import SingleElectronRays
from temsim.single_ray_job import request_bytes, run, trace


def editor(method="thin"):
    return dict(method=method, mode="imaging", illumination="micro_probe", revision=1, state={"test": 1})


def field_page():
    readout = SimpleNamespace(receiver="df", specimen={"specimen": "amorphous_carbon", "thickness_nm": 8.})
    projector = SimpleNamespace(mode=Mock(), output=Path("relay"), _basis_session=None)
    projector.mode.currentData.return_value = ("imaging", "camera")
    data = dict(geometry={"detector": "camera"}, calibration={"mode": "imaging"}, path_sha256="projection")
    page = SimpleNamespace(column_observation=readout, projector=projector, _outdated_profiles=set(),
                           illumination_mode="nano_probe", trial_directory=Path("trial"), _preview=None,
                           total_field_manifest=Path("profile"), result={"field_sha256": "active"},
                           projection=(data, object()))
    live = SimpleNamespace(_busy=lambda: False, running={}, pending={})
    return SimpleNamespace(_material_fields_active=True, fem_page=page, fem_live_tuning=live)


class CurrentColumnTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tab = SingleElectronRays()
        self.addCleanup(self.tab.close)
        self.panel = self.tab.emission
        self.addCleanup(self.panel.shutdown)
        self.context = editor()
        self.panel.bind_column("thin", lambda: self.context)
        self.start = self.enterContext(patch.object(self.panel.process, "start"))

    def emit(self):
        self.panel.emit_button.click()
        args = self.start.call_args.args[1]
        self.assertEqual(args[:2], ["-m", "temsim.single_ray_job"])
        self.assertNotIn("--profile", args)
        source = Path(args[args.index("--request")+1])
        output = Path(args[args.index("--output")+1])
        payload = json.loads(source.read_bytes())
        self.assertEqual(payload["context"], self.context)
        self.assertEqual(source.read_bytes(), request_bytes(self.context, payload["launch"]))
        info = dict(initial_energy_ev=payload["launch"]["energy_ev"], final_energy_ev=300000.,
                    component="camera", outcome="detected", landmarks=[["camera", 3000.]])
        with patch("temsim.single_ray_job.trace", return_value=(np.array([[0., 0., 0.], [0., .1, 3000.]]), info)):
            run(source, output)
        return source

    def finish(self):
        self.panel._finished(0, QProcess.ExitStatus.NormalExit)

    def test_finished_and_in_flight_results_do_not_follow_a_method_switch(self):
        self.assertTrue(self.panel.symmetry_button.isHidden())
        request = self.emit()
        expected = hashlib.sha256(request.read_bytes()).hexdigest()
        self.finish()
        self.assertEqual(self.tab._trace.metadata["request_sha256"], expected)
        self.panel.bind_column("coil", lambda: editor("coil"))
        self.assertIsNone(self.tab._trace)
        self.assertIsNone(self.tab.trajectory.getData()[0])
        self.assertFalse(self.tab._planes)
        self.context = editor("coil")
        self.emit()
        self.panel.bind_column("hard_edge_lens_fem", lambda: {})
        self.assertTrue(self.panel._cancelled)
        self.finish()
        self.assertIsNone(self.tab._trace)
        self.assertIsNone(self.panel._work)

    def test_recheck_inputs_after_job_even_if_signal_was_not_delivered(self):
        for key, value in (("revision", 2), ("state", {"test": 2}), ("mode", "diffraction")):
            self.context = editor()
            self.emit()
            self.context[key] = value
            self.finish()
            self.assertIsNone(self.tab._trace)
            self.assertIn("changed", self.panel.status.text())

    def test_selection_uses_the_live_holder_and_actual_receiver(self):
        window = field_page()
        context = MainWindow._single_electron_context(window)
        self.assertEqual(context["receiver"], "df")
        self.assertEqual(context["field_sha256"], "active")
        self.assertEqual(context["specimen"]["thickness_nm"], 8.)
        self.assertEqual(context["projection_sha256"], "projection")
        window.fem_page.illumination_mode = "micro_probe"
        self.assertEqual(MainWindow._single_electron_context(window)["receiver"], "camera")
        window.fem_page.projector.mode.currentData.return_value = ("diffraction", "camera")
        with self.assertRaisesRegex(ValueError, "Recalibrate"):
            MainWindow._single_electron_context(window)

    def test_preview_or_missing_fem_relay_does_not_fall_back_to_a_different_field(self):
        window = field_page()
        self.panel.bind_column("hard_edge_lens_fem", lambda: MainWindow._single_electron_context(window))
        window.fem_live_tuning.pending["C2"] = 1.
        self.panel.emit_button.click()
        self.start.assert_not_called()
        window.fem_live_tuning.pending.clear()
        window.fem_page._preview = object()
        self.panel.emit_button.click()
        self.start.assert_not_called()
        window.fem_page._preview = window.fem_page.projection = None
        self.panel.emit_button.click()
        self.start.assert_not_called()
        self.assertIn("calibration", self.panel.status.text())

    def test_editor_method_cannot_be_relabelled(self):
        state = SimpleNamespace(simulation_mode="unified", round_lens_field_model="copper_coil")
        with patch("temsim.instrument_snapshot.InstrumentSnapshot.from_dict") as snapshot:
            snapshot.return_value.restore.return_value = state
            with self.assertRaisesRegex(ValueError, "does not own"):
                trace(editor("thin"), {})
            with patch("temsim.editor_single_ray.trace_editor") as solver:
                trace(editor("coil"), {"energy_ev": .5})
                solver.assert_called_once_with(state, {"energy_ev": .5})
