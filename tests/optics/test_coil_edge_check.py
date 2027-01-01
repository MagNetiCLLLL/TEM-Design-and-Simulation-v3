"""Selected camera IDs and native segment handoffs in the Ideal Coil edge check."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import coil_edge_check as edge


class EdgeCheckTests(unittest.TestCase):
    def setUp(self):
        common = dict(request_sha256="request", electrons_sha256="electrons", mesh={"column": "fixed"},
                      illumination="nano_probe")
        self.summary = dict(**common, mode="imaging", count=3, specimen=2, detectors={"camera": 2})
        self.rows = [
            dict(key="tube", kind="bore", radius_mm=3., z_mm=2., sampled_clearance_mm=1., id=41),
            dict(key="aperture", kind="aperture", radius_mm=1., z_mm=3., sampled_clearance_mm=.1, id=73)]
        self.replay = dict(camera_survivor_margins=self.rows, replayed=2, all_incident=True,
                           max_endpoint_difference_mm=0.)
        self.gradient = dict(**common, projection="imaging",
                             active=dict(projection=dict(camera=2, specimen=2, replay=self.replay)))
        self.data = dict(source_id=np.array([73, 15, 41]), component=np.array(["camera", "C2", "camera"]),
                         terminal_mm=np.array([[.3, 0., 5.], [0., 0., .5], [.2, 0., 5.]]),
                         sample=np.zeros((3, 6)))
        self.data["sample"][1] = np.nan

    def selected(self):
        return edge.selected(self.data, self.summary, self.gradient)

    def test_union_preserves_source_identity_and_deduplicates(self):
        ids, _, camera, _ = self.selected()
        np.testing.assert_array_equal(ids, [73, 41])
        np.testing.assert_array_equal(camera[:, 0], [.3, .2])
        self.rows[1]["id"] = 41
        np.testing.assert_array_equal(self.selected()[0], [41])

    def test_reject_unrelated_or_partial_replay(self):
        for key in ("mesh", "illumination", "request_sha256", "electrons_sha256", "projection"):
            with self.subTest(key=key), patch.dict(self.gradient, {key: "different"}):
                with self.assertRaisesRegex(ValueError, "full projection"):
                    self.selected()
        for bad in (dict(all_incident=False), dict(replayed=1), dict(max_endpoint_difference_mm=np.nan)):
            with patch.dict(self.replay, bad), self.assertRaisesRegex(ValueError, "full projection"):
                self.selected()

    def test_reject_non_camera_ids_and_duplicate_sources(self):
        for bad in (15, 999):
            with patch.dict(self.rows[0], id=bad), self.assertRaisesRegex(ValueError, "selected camera"):
                self.selected()
        self.data["source_id"][2] = 73
        with self.assertRaisesRegex(ValueError, "source census"):
            self.selected()

    def segmented(self, segments, stop=False, incomplete=False):
        state = SimpleNamespace(history_step_mm=.5, sample=SimpleNamespace(z_mm=1.),
                                camera=SimpleNamespace(key="camera", z_mm=5.))
        geometry = SimpleNamespace(rows=[("tube", None), ("aperture", None)],
            axial_lower_m=np.array([.001, .003]), axial_upper_m=np.array([.005, .003]),
            radii_mm=np.array([3., 1.]), origins_mm=np.zeros((2, 3)), aperture=[False, True], native=[True, True])

        def plan(state, start, end, events, count):
            self.assertEqual(count, 3)
            self.assertEqual(state.history_step_mm, .5 if segments == 1 else np.finfo(float).eps)
            z = np.arange(start, end+1.)
            return SimpleNamespace(start=start, end=end, z_mm=z if not incomplete else z[:-1],
                                   unified_runtime=SimpleNamespace(geometry=geometry))

        def transport(state, section, phase, incident):
            self.assertFalse(incident)
            self.assertEqual(state.history_step_mm, .5 if segments == 1 else np.finfo(float).eps)
            np.testing.assert_array_equal(phase, np.full((2, 6), section.start-1.))
            z = np.arange(section.start, section.end+1.)
            x = np.array([[0., 0.], [0., 2.], [.9, 0.], [0., .1], [.3, .2]])
            if state.step_mm < .05:
                x[-1, 0] += .002
                x[1, 1] -= .001
            x = x[z.astype(int)-1]*.001
            alive = np.full(2, section.end < 5. and not stop)
            labels = np.full(2, "tube" if stop else "camera")
            return np.full_like(phase, section.end-1.), alive, np.full(2, 5.), labels, z, x, x*0.

        with patch.multiple(edge, _plan=plan, _transport=transport, active_column_events=lambda s: (),
                            section_limits=lambda s: (0., 5.), compile_contact_geometry=lambda g: g):
            return edge.trace(state, 3, self.selected(), segments)

    def test_preserve_phase_and_merge_approaches_in_different_segments(self):
        original = self.segmented(1)
        self.assertAlmostEqual(original["max_camera_shift_mm"], 0.)
        self.assertEqual(original["history"], "GUI sampling")
        for n in (2, 4):
            fine = self.segmented(n)
            json.dumps(fine, allow_nan=False)
            self.assertAlmostEqual(fine["step_mm"], .05/n)
            self.assertEqual(fine["history"], "all integration nodes")
            self.assertAlmostEqual(fine["max_camera_shift_mm"], .002)
            self.assertEqual(fine["camera_shifts"][0]["id"], 73)
            tube, aperture = fine["camera_survivor_margins"]
            self.assertAlmostEqual(tube["change_mm"], .001)
            self.assertAlmostEqual(aperture["change_mm"], 0.)
            self.assertEqual((tube["id"], aperture["id"]), (41, 73))

    def test_fail_on_new_interception_or_stale_values(self):
        with self.assertRaisesRegex(ValueError, "Early stop"):
            self.segmented(2, stop=True)
        with self.assertRaisesRegex(ValueError, "Incomplete integration"):
            self.segmented(2, incomplete=True)
        self.data["terminal_mm"][0, 0] += .02
        with self.assertRaisesRegex(ValueError, "camera coordinates"):
            self.segmented(1)
        self.rows[1]["sampled_clearance_mm"] += .1
        with self.assertRaisesRegex(ValueError, "closest approach"):
            self.segmented(1)
