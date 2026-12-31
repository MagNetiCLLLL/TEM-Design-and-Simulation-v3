"""Batched editor display admission, ray joins, stale settings and cancellation."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QEvent, QProcess, Qt
from PySide6.QtWidgets import QApplication, QWidget

from temsim.gui.batched_rays import BatchedRaysDialog, batch_request, read_batch
from temsim.gui.calculation_request import resolve_request_step_mm


class _Instrument(QWidget):
    method = "coil"
    revision = 7

    def _single_electron_context(self):
        return dict(method=self.method, illumination="nano_probe", mode="diffraction",
                    revision=self.revision)

    def _single_electron_preview_identity(self):
        return self.method, self.revision

    def _particle_ray_count(self, **kwargs):
        return 4

    def _particle_step_mm(self, **kwargs):
        return 0.1


class BatchRayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.owner = _Instrument()
        self.addCleanup(self._close_owner)
        self.dialog = BatchedRaysDialog(self.owner)
        self.dialog.setAttribute(Qt.WidgetAttribute.WA_DontShowOnScreen)
        self.addCleanup(self.dialog.close)
        self.folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.request = batch_request(self.owner)
        arrays = dict(points=np.array([[0., 0., 0.], [.01, .02, 1.], [.02, .01, 2.],
                                      [0., 0., 0.], [.02, .03, 1.], [.01, .02, 2.],
                                      [0., 0., 0.], [.04, .01, .75]]),
                      offsets=np.array([0, 3, 6, 8]), source_id=np.array([8, 9, 6]),
                      component=np.array(["bf", "bf", "aperture"]))
        self.paths = self.folder/"paths.npz"
        np.savez(self.paths, **arrays)
        self.electrons = self.folder/"electrons.npz"
        np.savez(self.electrons, source_id=[6, 8, 9, 7], component=["aperture", "bf", "bf", "tip"],
                 gun_exit=[True, True, True, False], sample=[[np.nan], [.01], [.01], [np.nan]])
        self.census = dict(self.owner._single_electron_context(), count=4, gun_exits=3,
                           specimen=2, specimen_current_pa=.001, seconds=1., batch_count=2,
                           detectors=dict(bf=2), stops=dict(tip=1, aperture=1),
                           step_mm=resolve_request_step_mm("High accuracy", .1),
                           request_sha256=sha256(self.request).hexdigest(),
                           paths_sha256=sha256(self.paths.read_bytes()).hexdigest(),
                           electrons_sha256=sha256(self.electrons.read_bytes()).hexdigest(),
                           landmarks=[["Tip", 0.], ["C2 aperture", .75], ["BF", 2.]])
        self.save()

    def _close_owner(self):
        # Deliver WA_DeleteOnClose while the parent and plot are still held.
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.owner.close()
        self.owner.deleteLater()
        self.app.sendPostedEvents(None, QEvent.Type.DeferredDelete)
        self.app.processEvents()

    def save(self):
        (self.folder/"result.json").write_text(json.dumps(self.census), encoding="utf8")

    def test_modeless_plot_preserves_zoom_and_drops_stale_results(self):
        d = self.dialog
        d.show()
        d.start(self.folder)
        self.app.processEvents()
        self.assertFalse(d.isModal())
        self.assertEqual(d.result["specimen"], 2)
        self.assertEqual(len(d._planes), 3)
        self.assertEqual(d._planes[1].pen.style(), Qt.PenStyle.DashLine)
        self.assertEqual(len(d._groups), 2)
        hits, coords = d._groups[-1]
        np.testing.assert_array_equal(np.flatnonzero(np.isnan(coords[:, 2])), [3, 7])
        d.plot.setXRange(.7, 1., padding=0.)
        before = d.plot.getViewBox().viewRange()
        d.projection_controls.yz.click()
        self.assertEqual(d.plot.getViewBox().viewRange(), before)
        np.testing.assert_allclose(hits.yData, coords[:, 1], equal_nan=True)
        self.owner.revision += 1
        d.check_current()
        self.assertIsNone(d.result)
        self.assertFalse(d.plot.listDataItems())

    def test_request_mode_and_control_cannot_change(self):
        self.owner.revision += 1
        with self.assertRaisesRegex(ValueError, "different column"):
            read_batch(self.folder, batch_request(self.owner))
        self.owner.method = "hard_edge_lens_fem"
        with self.assertRaisesRegex(ValueError, "Thin Lens"):
            batch_request(self.owner)

    def test_corrupted_census_and_trajectories_are_rejected(self):
        self.census["detectors"] = {"camera": 2}
        self.save()
        with self.assertRaisesRegex(ValueError, "Terminal counts"):
            read_batch(self.folder, self.request)
        self.paths.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "trajectories"):
            read_batch(self.folder, self.request)

    def test_binds_to_current_detector_and_population(self):
        with np.load(self.paths) as file:
            arrays = dict(file)
        arrays["source_id"] = np.array([6, 9, 8])
        np.savez(self.paths, **arrays)
        self.census["paths_sha256"] = sha256(self.paths.read_bytes()).hexdigest()
        self.save()
        with self.assertRaisesRegex(ValueError, "recorded stops"):
            read_batch(self.folder, self.request)
        self.electrons.write_bytes(b"other")
        with self.assertRaisesRegex(ValueError, "electron states"):
            read_batch(self.folder, self.request)

    def test_worker_launch_and_cancellation_only_target_a_live_job(self):
        d = self.dialog
        with patch.object(d._worker, "start") as start, patch.object(d, "_stop_tree") as stop:
            d.start()
            self.assertIn("temsim.editor_batch_job", start.call_args.args[1])
            self.assertEqual(Path(start.call_args.args[1][-2]).read_bytes(), self.request)
            d.cancel()
            stop.assert_not_called()
            with patch.object(d._worker, "state", return_value=QProcess.ProcessState.Running):
                d.cancel()
            stop.assert_called_once()
            self.assertIsNone(d._request)
