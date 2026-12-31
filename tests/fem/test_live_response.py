"""Local current response is only a provisional display of the captured particles."""
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from temsim.fem.illumination import LENSES
from tools.nanoprobe_total_field.live_response import LiveResponse


class ResponseTests(unittest.TestCase):
    def setUp(self):
        self.up = {v + "/a": 1. for v in LENSES.values()}
        self.up.update({"objective_lens/b": 1., "probe_hpol_hexapole_y": -.1})
        self.down = {"OL": 1., "P1": 2., "Image HX1 X": 0.}
        self.active = Mock(return_value=np.ones(2, bool))
        self.session = SimpleNamespace(plan={"current_A": self.up}, amps=self.down,
                                       trace=Mock(side_effect=self.trace),
                                       base=SimpleNamespace(geometry=SimpleNamespace(active=self.active)))
        self.session.original = (None, np.array([1., 2.]), None)
        self.reference = self.trace(self.up, self.down)
        self.response = LiveResponse(self.session, self.reference)

    def trace(self, currents, amps, superseded=None):
        self.assertEqual(currents["objective_lens/a"], currents["objective_lens/b"])
        self.assertEqual(currents["objective_lens/a"], amps["OL"])
        shift = (currents["objective_lens/a"]-1. + currents["condenser_lens_1/a"]-1.
                 + currents["probe_hpol_hexapole_y"]+.1)
        before = np.full((2, 3, 2), shift*1.e-5, np.float32)
        after = before.astype(float)
        after[:, 1:] += shift + shift**2 + amps["P1"]-2. + amps["Image HX1 X"]
        state = np.full((2, 4), shift*1.e-8)
        return dict(upstream=before, xy_mm=after, exit_state=state, hit=np.ones(2, bool),
                    z_mm=np.arange(3.), source_ids=np.array([1, 17]))

    def test_one_signed_drive_only_with_two_additional_checks(self):
        r = self.response
        names = ["C1", "HPOL Y", "OL", "Image HX1 X", "P1"]
        self.assertTrue(r.prepare(names, lambda: False))
        self.assertEqual(len(r.tables), len(names))
        self.assertEqual(self.session.trace.call_count, 4*len(names))
        self.assertIs(r.lookup(self.up, self.down), self.reference)
        for name in names:
            with self.subTest(name=name):
                radius = r.tables[name][0]
                setting = r._setting(name, r.values[name]-.38*radius)
                packet = r.lookup(*setting)
                direct = self.trace(*setting)
                for k in ("xy_mm", "upstream"):
                    np.testing.assert_allclose(packet[k], direct[k], atol=1.e-10)
                self.assertIsNone(r.lookup(*r._setting(name, r.values[name]+1.01*radius)))
                np.testing.assert_array_equal(packet["source_ids"], [1, 17])
        self.assertIsNone(r.lookup(self.up, self.down | {"OL": 1.0001}))
        self.assertIsNone(r.lookup(self.up, self.down | {"P1": 2.0001, "Image HX1 X": .0001}))
        self.assertIsNone(r.lookup(self.up | {"extra": 1.}, self.down))
        self.assertIsNone(r.lookup(self.up, self.down | {"P1": np.nan}))
        self.active.return_value[0] = False
        self.assertIsNone(r.lookup(self.up, self.down | {"P1": 2.0001}))

    def test_downstream_edits_use_numeric_projection_of_interpolated_exit(self):
        r = self.response
        r.prepare(["C1", "OL"], lambda: False)
        for name in ("C1", "OL"):
            up, down = r._setting(name, 1.001)
            down = down | {"P1": 2.005}
            direct = self.trace(up, down)
            self.session.project = Mock(return_value=direct)
            self.assertIs(r.lookup(up, down), direct)
            beam, amps, stop = self.session.project.call_args.args
            self.assertEqual(amps, down)
            self.assertIsNone(stop)
            np.testing.assert_allclose(beam[0], direct["exit_state"], atol=1.e-20)
            self.assertIs(beam[1], self.session.original[1])
            np.testing.assert_allclose(beam[2], direct["upstream"], atol=1.e-14)
            direct["hit"][0] = False
            self.assertIsNone(r.lookup(up, down))
            self.assertIsNone(r.lookup(up, down | {"OL": 2.}))
            self.assertEqual(self.session.project.call_count, 2)
            self.session.project.side_effect = ValueError("Outside entrance")
            self.assertIsNone(r.lookup(up, down))
            self.session.project.side_effect = InterruptedError
            with self.assertRaises(InterruptedError):
                r.lookup(up, down)

    def test_strong_curvature_requires_independent_quarter_checks(self):
        def curved(*args, **kwargs):
            sample = self.trace(*args, **kwargs)
            delta = args[0]["objective_lens/a"]-1.
            sample["xy_mm"][:, -1] += 500.*delta**3 - 10000.*delta**4
            return sample
        self.session.trace.side_effect = curved
        r = self.response
        r.prepare(["OL"], lambda: False)
        self.assertEqual(self.session.trace.call_count, 8)
        self.assertEqual(len(r.tables["OL"][2]), 4)
        for value in (1.009, .997):
            args = r._setting("OL", value)
            np.testing.assert_allclose(r.lookup(*args)["xy_mm"], curved(*args)["xy_mm"], atol=1.e-8)

    def test_loss_at_outer_endpoint_shrinks_range(self):
        def clipped(*args, **kwargs):
            sample = self.trace(*args, **kwargs)
            if abs(args[0]["condenser_lens_1/a"]-1.) > .006:
                sample["hit"][1] = False
            return sample
        self.session.trace.side_effect = clipped
        self.response.prepare(["C1"], lambda: False)
        self.assertEqual(self.response.tables["C1"][0], .005)

    def test_interrupt_drops_partial_tables_and_resumes(self):
        r = self.response
        self.assertFalse(r.prepare(["OL", "P1"], lambda: self.session.trace.call_count >= 5))
        self.assertEqual(set(r.tables), {"OL"})
        self.assertTrue(r.prepare(["OL", "P1"], lambda: False))
        self.assertEqual(self.session.trace.call_count, 9)
        self.assertEqual(set(r.tables), {"OL", "P1"})

    def test_reject_lost_or_swapped_ids_and_large_handoff_errors(self):
        def changed(*args, **kwargs):
            sample = self.trace(*args, **kwargs)
            if mode == "ids":
                sample["source_ids"] = sample["source_ids"][::-1]
            elif mode == "miss":
                sample["hit"][1] = False
            elif mode == "invalid":
                sample["xy_mm"][0, 1, 0] = np.nan
            elif mode == "angle":
                sample["exit_state"][:, 2] += 2.e-6
            elif mode == "nonlinear":
                sample["upstream"][:, -1] += 1.e-6
            return sample

        for mode in ("ids", "miss", "invalid", "nonlinear", "angle"):
            with self.subTest(mode=mode):
                self.session.trace.side_effect = changed
                response = LiveResponse(self.session, self.reference)
                response.prepare(["C1"], lambda: False)
                self.assertFalse(response.tables)
        self.session.trace.side_effect = self.trace
        with patch("tools.nanoprobe_total_field.live_response.MAX_BYTES", 0):
            self.response.prepare(["C1"], lambda: False)
        self.assertFalse(self.response.tables)
