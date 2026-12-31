"""Fail closed on disconnected provisional diagrams and altered beam identifiers."""
from hashlib import sha256
from io import BytesIO
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication

from temsim.fem.live_buffer import LiveBuffer
from temsim.fem.ray_paths import FEMRayPaths
from temsim.gui.fem_live_preview import PathPreview, unpack
from temsim.gui.fem_live_tuning import _Drive


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def test_mapped_packets_keep_exact_values_and_previous_snapshot(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        reader = LiveBuffer(folder, 2, 3, 4, create=True)
        self.addCleanup(reader.close)
        writer = LiveBuffer(folder, 2, 3, 4)
        self.addCleanup(writer.close)
        data = dict(upstream=np.arange(12, dtype=np.float32).reshape(2, 3, 2),
                    source_ids=np.array([9, 27], dtype=np.int64),
                    z_mm=np.arange(4, dtype=np.float64),
                    xy_mm=np.arange(16, dtype=np.float64).reshape(2, 4, 2) / 7.,
                    hit=np.array([True, False]))
        digest = writer.publish(data)
        first = reader.read(digest)
        for actual, expected in zip(first, data.values(), strict=True):
            self.assertEqual(actual.dtype, expected.dtype)
            self.assertFalse(actual.flags.writeable)
            np.testing.assert_array_equal(actual, expected)
        data["xy_mm"][0, 0, 0] = 1.e-15
        second = reader.read(writer.publish(data))
        self.assertEqual(first[3][0, 0, 0], 0.)
        self.assertEqual(second[3][0, 0, 0], 1.e-15)
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            reader.read(digest)
        with self.assertRaisesRegex(ValueError, "layout"):
            writer.publish(dict(data, xy_mm=data["xy_mm"].astype(np.float32)))
        with self.assertRaisesRegex(ValueError, "size"):
            LiveBuffer(folder, 2, 3, 5)

    def test_prewarm_requires_same_controls_landings_and_matched_paths(self):
        preview = PathPreview(None)
        preview.priming = True
        preview.worker = SimpleNamespace(state=lambda: QProcess.Running)
        preview.context = ("profile", "trial", "camera")
        preview.incident = object()
        data = {"incident_landings_sha256": "digest", "drive": 1.}
        paths = FEMRayPaths(np.arange(2), np.zeros((1, 2, 2)), np.array([123]), np.array([4]))
        preview.data, preview.projection = data.copy(), paths
        coords = paths.xy_mm.copy()
        accepted = FEMRayPaths(paths.z_mm, coords, paths.source_ids, paths.groups)
        page = SimpleNamespace(ray_paths=preview.incident, total_field_manifest="profile", trial_directory="trial",
                               projection=(data, accepted), projector=SimpleNamespace(_controls=lambda: "camera"))
        captured = {("Projection", "P2"): 1.}
        with patch("temsim.fem.projection_state.freeze_projection", side_effect=lambda d: d["drive"]):
            page.trial_directory = "other"
            self.assertFalse(preview.adopt(page, captured))
            page.trial_directory = "trial"
            for key in data:
                original, data[key] = data[key], "other"
                self.assertFalse(preview.adopt(page, captured))
                data[key] = original
            coords[0, -1, 0] = 1.e-14
            self.assertFalse(preview.adopt(page, captured))
            coords[:] = 0.
            self.assertTrue(preview.adopt(page, captured))
            self.assertFalse(preview.priming)
            self.assertIs(preview.projection, accepted)
            self.assertFalse(preview.adopt(page, captured))
        preview.worker = None
        preview.close()

    def test_worker_keeps_the_newest_command_while_presenting_a_drag(self):
        preview = PathPreview(None)
        folder = self.enterContext(TemporaryDirectory())
        preview.folder = SimpleNamespace(path=lambda: folder)
        paths = FEMRayPaths(np.arange(2), np.zeros((1, 2, 2)), np.array([123]), np.array([3]))
        preview.incident = preview.projection = paths
        preview.data = {"geometry": {}, "field": {}, "calibration": {}}
        file = Path(folder) / "rays.npz"
        np.savez(file, upstream=paths.xy_mm, z_mm=paths.z_mm, source_ids=paths.source_ids,
                 xy_mm=paths.xy_mm, hit=np.array([True]))
        digest = sha256(file.read_bytes()).hexdigest()
        queue = []
        preview.worker = SimpleNamespace(canReadLine=lambda: bool(queue), readLine=lambda: queue.pop(0))
        key = ("Projection", "P2")
        preview.sent = 4, {key: 1.03}
        preview.serial = preview.request = 8
        interim, accepted = [], []
        preview.tracking.connect(lambda _, values: interim.append(values))
        preview.ready.connect(accepted.append)
        with patch.object(preview, "_send") as send:
            queue.extend([f"PATHS {n} {digest}".encode() for n in (3, 4)])
            preview._receive(preview.worker)
            self.assertEqual(interim, [{key: 1.03}])
            self.assertFalse(accepted)
            self.assertEqual(preview.request, 8)
            send.assert_called_once()
            preview.sent, preview.request = (8, {key: 1.04}), None
            queue.append(f"PATHS 8 {digest}".encode())
            preview._receive(preview.worker)
            self.assertEqual(len(accepted), 1)
            self.assertEqual(len(interim), 1)
        preview.worker = None
        preview.close()

    def test_objective_one_signed_value_reaches_both_packs_and_the_projector(self):
        import json

        preview = PathPreview(None)
        preview.active = True
        preview.winding = {"objective_lens/top": -11., "objective_lens/bottom": -11.}
        preview.data = dict(calibration=dict(currents_a={"OL": -11., "P2": 2.}))
        commands = []
        preview.worker = SimpleNamespace(write=lambda msg: commands.append(json.loads(msg)))
        preview.values = {("Projection", "Image TL11"): 4.125}
        preview.edit(("Illumination", "OL"), -10.25)
        self.assertEqual(commands[0]["currents"], dict.fromkeys(preview.winding, -10.25))
        self.assertEqual(commands[0]["amps"], {"OL": -10.25, "P2": 2., "Image TL11": 4.125})
        self.assertEqual(preview.winding["objective_lens/top"], -11.)
        preview.worker = None
        preview.close()
        row = _Drive(("Illumination", "OL"), -11.)
        row.maximum.setText("0")
        with self.assertRaisesRegex(ValueError, "energized objective"):
            row.bounds(-11.)
        row.deleteLater()

    def test_release_preempts_a_drag_and_ignores_the_late_packet(self):
        import json

        preview = PathPreview(None)
        folder = Path(self.enterContext(TemporaryDirectory()))
        preview.folder = SimpleNamespace(path=lambda: str(folder))
        paths = FEMRayPaths(np.arange(2), np.zeros((1, 2, 2)), np.array([123]), np.array([3]))
        preview.incident = preview.projection = paths
        preview.winding = {}
        preview.data = dict(geometry={}, field={}, calibration=dict(currents_a={"P2": 2.}))
        queue, messages, rejected, accepted, tracking = [], [], [], [], []
        preview.worker = SimpleNamespace(canReadLine=lambda: bool(queue), readLine=lambda: queue.pop(0),
                                         write=lambda buf: messages.append(json.loads(buf)))
        preview.ready.connect(accepted.append)
        preview.unavailable.connect(rejected.append)
        preview.tracking.connect(lambda *_: tracking.append(True))
        preview.active = True
        with patch("temsim.gui.fem_live_preview.set_lenses", side_effect=lambda _, v: v):
            for value in (1.0, 1.1, 1.2):
                preview.edit(("Illumination", "C2"), value)
            self.assertEqual(len(messages), 1)
            preview.release()
            preview.release()
        self.assertEqual([m["serial"] for m in messages], [1, 3])
        self.assertEqual(messages[1]["currents"]["C2"], 1.2)
        self.assertEqual(messages[1]["amps"]["P2"], 2.)
        self.assertEqual((folder / "released").read_text(), "3")
        file = folder / "rays.npz"
        np.savez(file, upstream=paths.xy_mm, z_mm=paths.z_mm, source_ids=paths.source_ids,
                 xy_mm=paths.xy_mm, hit=np.array([True]))
        digest = sha256(file.read_bytes()).hexdigest()
        queue.extend([b"PATHS 1 obsolete", b"NO_PATHS 1 stopped", f"PATHS 3 {digest}".encode()])
        preview._receive(preview.worker)
        self.assertEqual(len(accepted), 1)
        self.assertFalse(tracking or rejected or preview.busy)
        preview.worker = None
        preview.close()

    def test_local_fit_yields_to_edits_resumes_only_after_idle_and_stops_on_close(self):
        import json

        preview = PathPreview(None)
        folder = Path(self.enterContext(TemporaryDirectory()))
        preview.folder = SimpleNamespace(path=lambda: str(folder))
        preview.winding = {}
        preview.data = dict(calibration=dict(currents_a={"P2": 2.}))
        commands, replies = [], []
        preview.worker = SimpleNamespace(canReadLine=lambda: bool(replies), readLine=lambda: replies.pop(0),
                                         write=lambda msg: commands.append(json.loads(msg)))
        preview.active = True
        preview.prepare_drives([("Projection", "P2"), ("Illumination", "C2")])
        self.assertEqual(commands, [dict(prepare=["C2", "P2"], serial=0)])
        preview.edit(("Projection", "P2"), 2.01)
        self.assertEqual((folder/"released").read_text(), "1")
        self.assertEqual(commands[-1]["amps"], dict(P2=2.01))
        replies.append(b'RESPONSE 0 ["C2"]')
        preview._receive(preview.worker)
        self.assertTrue(preview.resume.isActive())
        preview._prepare_responses()
        self.assertEqual(len(commands), 2)
        preview.busy = False
        preview._prepare_responses()
        self.assertEqual(commands[-1], dict(prepare=["C2", "P2"], serial=1))
        replies.append(b'RESPONSE 1 ["P2", "C2"]')
        preview._receive(preview.worker)
        self.assertFalse(preview.warm_drives)
        self.assertEqual(preview.prepared_count, 2)
        preview.worker = None
        preview.close()
        self.assertFalse(preview.resume.isActive())

    def test_same_event_edits_send_one_vector_and_release_needs_no_timer_tick(self):
        import json
        p = PathPreview(None)
        messages = []
        p.worker = SimpleNamespace(write=lambda msg: messages.append(json.loads(msg)))
        p.active = True
        p.winding = {"condenser_lens_1/a": 1., "condenser_lens_2/a": 2.}
        p.data = {"calibration": {"currents_a": {"P2": 3.}}}
        p.edit(("Illumination", "C1"), 1.01, dragging=True)
        p.edit(("Illumination", "C2"), 1.98, dragging=True)
        p.edit(("Projection", "P2"), 3.02, dragging=True)
        self.assertFalse(messages)
        p.release()
        self.app.processEvents()
        self.assertEqual(messages, [dict(serial=3, currents={"condenser_lens_1/a": 1.01,
                                                            "condenser_lens_2/a": 1.98},
                                         amps={"P2": 3.02})])
        p.worker = None
        p.close()

    def test_adding_ranges_during_background_preparation_keeps_new_controls(self):
        import json
        p = PathPreview(None)
        messages, replies = [], []
        p.worker = SimpleNamespace(write=lambda msg: messages.append(json.loads(msg)),
                                   canReadLine=lambda: bool(replies), readLine=lambda: replies.pop(0))
        p.active = True
        p.prepare_drives([("Projection", "P2")])
        p.prepare_drives([("Projection", "P2"), ("Illumination", "C1")])
        self.assertEqual(len(messages), 1)
        replies.append(b'RESPONSE 1 ["P2"]')
        p._receive(p.worker)
        self.assertEqual(messages[-1]["prepare"], ["C1", "P2"])
        self.assertTrue(p.warming)
        replies.append(b'RESPONSE 1 ["P2", "C1"]')
        p._receive(p.worker)
        self.assertFalse(p.warming)
        self.assertEqual(p.prepared_count, 2)
        # The selected set can shrink after speculative preparation.
        p.prepare_drives([("Illumination", "C1")])
        self.assertEqual(p.prepared_count, 1)
        self.assertFalse(p.warming or p.warm_drives)
        self.assertEqual(len(messages), 2)
        p.worker = None
        p.close()

    def test_drag_priority_is_scoped_to_active_preview(self):
        p = PathPreview(None)
        p.active = True
        key = ("Projection", "P2")
        with patch("temsim.gui.fem_live_preview.sys.platform", "win32"), patch(
                "temsim.gui.fem_live_preview._paint_priority", return_value=True) as adjust:
            p.worker = object()
            p.edit(key, .2, dragging=True)
            p.edit(key, .3, dragging=True)
            adjust.assert_called_once_with(True)
            self.assertTrue(p.paint_window.isActive())
            p.worker = None
            p.close()
            adjust.assert_called_with(False)
            self.assertFalse(p.paint_window.isActive())
            adjust.reset_mock()
            adjust.return_value = False
            p.worker = object()
            p.active = True
            p.edit(key, .4, dragging=True)
            p.worker = None
            p.close()
            adjust.assert_called_once_with(True)

    def test_center_tick_restores_the_exact_binary_capture(self):
        for value in (-7.184928108717162, 2.720979778790466, 4.913919159493307, -149.0326446363306):
            row = _Drive(("Projection", "P2"), value)
            sent = []
            row.edited.connect(sent.append)
            row.arm(True, value)
            self.assertFalse(sent)
            row.slider.setValue(5080)
            row.slider.setValue(5000)
            self.assertEqual(sent[-1], value)
            row.close()

    def test_intercepted_and_mismatched_paths_cannot_supply_a_census(self):
        incident = FEMRayPaths(np.array([0., 1.]), np.zeros((3, 2, 2)),
                               np.array([8, 21, 34]), np.array([1, 3, 3]))
        down = FEMRayPaths(np.array([1., 2.]), np.zeros((2, 2, 2)), np.array([21, 34]), np.array([4, 4]))
        xy = down.xy_mm.copy()
        xy[1, -1] = np.nan
        expected = dict(source_ids=down.source_ids, upstream=incident.xy_mm[1:],
                        z_mm=down.z_mm, xy_mm=xy, hit=np.array([True, False]))

        def read(**edits):
            buf = BytesIO()
            np.savez(buf, **(expected | edits))
            raw = buf.getvalue()
            return unpack(raw, sha256(raw).hexdigest(), incident, down)

        front, back = read()
        self.assertEqual(back.groups.tolist(), [4, 5])
        np.testing.assert_array_equal(front.source_ids, back.source_ids)
        lost = expected["upstream"].copy()
        lost[1, -1] = np.nan
        unseen = xy.copy()
        unseen[1] = np.nan
        clipped, downstream = read(upstream=lost, xy_mm=unseen)
        self.assertEqual(clipped.groups.tolist(), [3, 6])
        self.assertEqual(downstream.groups.tolist(), [4, 6])
        partial = read(upstream=lost, xy_mm=unseen, pending=np.array([False, True]))
        self.assertEqual(partial[0].groups.tolist(), [3, 7])
        self.assertEqual(partial[1].groups.tolist(), [4, 7])
        for invalid in (np.array([True]), np.array([0, 1]), np.array([True, False])):
            with self.assertRaises(ValueError):
                read(upstream=lost, xy_mm=unseen, pending=invalid)
        self.assertEqual(incident.groups.tolist(), [1, 3, 3])
        with self.assertRaises(ValueError):
            read(upstream=lost)
        with self.assertRaises(ValueError):
            read(upstream=lost, xy_mm=unseen, hit=np.ones(2, bool))
        with self.assertRaises(ValueError):
            read(upstream=lost[:, ::-1], xy_mm=unseen)
        lost[1, -1, 1] = 0.
        with self.assertRaises(ValueError):
            read(upstream=lost, xy_mm=unseen)
        for edits in (dict(source_ids=down.source_ids[::-1]), dict(z_mm=down.z_mm+1.),
                      dict(upstream=np.ones((2, 2, 2))), dict(hit=np.array([True, True]))):
            with self.assertRaises(ValueError):
                read(**edits)
        with self.assertRaises(ValueError):
            unpack(b"truncated", "", incident, down)
