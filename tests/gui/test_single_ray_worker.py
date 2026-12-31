"""Verify the actual preview decisions and the persistent worker's line protocol."""
from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.gui.single_electron_rays import SingleElectronRays
from temsim.gui.single_ray_identity import editor_preview_identity
from temsim.single_ray_job import serve
from temsim.single_ray_segments import current


class PersistentRayTests(unittest.TestCase):
    def test_failure_is_local_to_one_request_and_session_closes_on_eof(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            first, second = path/"bad", path/"next"
            sessions = []

            def job(request, output):
                sessions.append(current())
                if request == first:
                    raise ValueError("invalid tip")
                self.assertEqual((request, output), (second, path/"next.npz"))

            link = json.dumps(dict(request=str(second), output=str(path/"next.npz")))
            stream = StringIO()
            with patch("temsim.single_ray_job.run", job), redirect_stdout(stream):
                serve(first, path/"bad.npz", stream=StringIO(link+"\n"))
            replies = [json.loads(line.removeprefix("TEM_RAY_READY ")) for line in stream.getvalue().splitlines()]
            self.assertEqual([r["ok"] for r in replies], [False, True])
            self.assertIn("invalid tip", replies[0]["error"])
            self.assertIsNotNone(sessions[0])
            self.assertIs(sessions[0], sessions[1])
            self.assertIsNone(current())

    def test_identity_tracks_unannounced_optics_changes(self):
        from temsim.optics.column import default_state
        state = default_state()
        def key():
            return editor_preview_identity(state, "thin", ("nano_probe", "imaging"), 0)
        a = key()
        self.assertEqual(key(), a)
        state.step_mm *= .8
        self.assertNotEqual(key(), a)
        b = key()
        state.camera.inserted = not state.camera.inserted
        self.assertNotEqual(key(), b)


class PanelPreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.tab = SingleElectronRays()
        self.addCleanup(self.tab.close)
        self.panel = self.tab.emission
        self.addCleanup(self.panel.shutdown)
        self.context = dict(method="thin", mode="imaging", illumination="micro_probe", revision=1)
        self.panel.bind_column("thin", lambda: self.context)
        self.start = self.enterContext(patch.object(self.panel.process, "start"))

    def prime(self, margin=.1):
        for x in (.11, .12, .13):
            launch = dict(x_nm=x, y_nm=0., polar_deg=0., azimuth_deg=0., energy_ev=.3)
            info = dict(self.context, emission=launch, initial_energy_ev=.3, final_energy_ev=300000.,
                        detector="bf", component="bf", sample="vacuum", sample_reached=True,
                        outcome="detected", clearance_mm=margin, specimen_z_mm=1.,
                        landmarks=[["Tip", 0.], ["BF", 2.]])
            xyz = np.array([[x*1.e-6, 0., 0.], [x*1.e-5, 0., 1.], [x*.02, 0., 2.]])
            self.panel.cache.put(self.panel._key(), launch, xyz, info)

    def show(self, x):
        self.panel.inputs["x_nm"].setValue(x)
        self.panel.emit_button.click()

    def test_replay_and_interpolation_then_force_solver(self):
        self.prime()
        self.show(.12)
        self.assertIn("Exact replay", self.panel.status.text())
        self.show(.115)
        self.start.assert_not_called()
        self.assertTrue(self.panel.result.metadata["preview_only"])
        self.assertIn("no count", self.panel.status.text())
        self.panel.exact_button.click()
        self.assertIsNone(self.tab._trace)
        self.start.assert_called_once()
        self.assertIn("--serve", self.start.call_args.args[1])

    def test_near_edge_never_interpolates(self):
        self.prime(.001)
        self.show(.115)
        self.start.assert_called_once()

    def test_outside_range_requests_exact_path(self):
        self.prime()
        self.show(.14)
        self.start.assert_called_once()

    def test_new_context_even_at_same_tip_requires_new_solve(self):
        self.prime()
        self.show(.12)
        self.context["revision"] += 1
        self.show(.12)
        self.start.assert_called_once()

    def test_edit_then_change_column_clears_landmarks(self):
        self.prime()
        self.show(.12)
        self.panel.inputs["x_nm"].setValue(.125)
        self.assertIsNone(self.tab._trace)
        self.assertIsNone(self.tab.endpoint.getData()[0])
        self.panel.bind_column("coil", lambda: {})
        self.assertFalse(self.tab._planes)
