"""Live field superposition keeps its own scratch and a verified set of rays."""

from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from temsim.fem.illumination import LENSES
from tools.nanoprobe_total_field.live_fields import DisplayFields, _Field
from tools.nanoprobe_total_field.live_paths import LivePaths
from tools.nanoprobe_total_field.live_response import LiveResponse


class DisplayTests(unittest.TestCase):
    def test_disjoint_and_overlapping_updates_always_start_at_capture(self):
        source = np.arange(311*6, dtype=float).reshape(311, 3, 2)
        field = _Field(source)
        a = np.zeros_like(source)
        b = np.zeros_like(source)
        a[0:11] = 1.
        a[100:180] = -2.
        b[133:] = 4.
        da = field.difference(source+a)
        db = field.difference(source+b)
        for i in (1., -3., .5, 0., 1.):
            field.combine([("a", i, da), ("b", -i, db)])
            np.testing.assert_array_equal(field.output, source+i*(a-b))
            field.combine([("b", i, db)])
            np.testing.assert_array_equal(field.output, source+i*b)
        field.combine([])
        np.testing.assert_array_equal(field.output, source)
        np.testing.assert_array_equal(field.reference, source)

    def test_interrupted_overlapping_writes_restore_the_entire_region(self):
        reference = np.zeros((4096, 512))
        field = _Field(reference)
        parts = [(slice(0, len(reference)), np.ones(reference.size))]
        terms = [("C1", .5, parts), ("C2", 3., parts)]
        with self.assertRaises(InterruptedError):
            field.combine(terms, lambda: True)
        self.assertIsNone(field.previous)
        field.combine([])
        np.testing.assert_array_equal(field.output, reference)
        field.combine(terms)
        np.testing.assert_array_equal(field.output, 3.5)

    def make_bank(self):
        up = {v+"/a": 1. for v in LENSES.values()}
        up.update({"objective_lens/b": 1., "probe_hpol_hexapole_y": -.1})
        s = SimpleNamespace(
            plan={"current_A": up}, amps={"OL": 1., "P1": -2.},
            bundle=SimpleNamespace(inner=np.zeros((5, 21, 3))),
            base=SimpleNamespace(coeff=np.zeros((7, 2, 4)), hexes=np.zeros((7, 11))))
        model = LiveResponse(s, {})
        return model, DisplayFields(s, model)

    def test_early_checks_keep_reset_packet_exact_after_column_verification(self):
        model, model_fields = self.make_bank()
        model.fields = model_fields
        accepted = SimpleNamespace(reference={}, bundle=model_fields.column)
        self.assertIsNot(model.reference, accepted.reference)
        model.attach_verified_column(accepted)
        self.assertIs(model.lookup(model.up, model.down), accepted.reference)
        self.assertIs(model_fields.session, accepted)
        self.assertIs(model.session, accepted)

    def test_early_checks_release_field_bank_on_allocation_failure(self):
        model, bank = self.make_bank()
        model.fields = bank
        model.checked.add("P1")
        model.fields.attach_column = Mock(side_effect=MemoryError)
        model.attach_verified_column(SimpleNamespace(reference={}, bundle=None))
        self.assertIsNone(model.fields)
        self.assertNotIn("P1", model.checked)
        self.assertIsNone(model.lookup(*model._setting("P1", -2.1)))

    def test_series_objective_requires_matching_both_sides_and_validation(self):
        model, bank = self.make_bank()
        bank.column.inner[3] = 3.
        bank.session.base.coeff[1] = -1.
        bank.capture("OL", .01)
        up, down = model._setting("OL", 1.03)
        self.assertIsNone(bank.factors(up, down))
        bank.valid.add("OL")
        terms = bank.factors(up, down)
        for field, changes in zip(bank.fields, terms):
            field.combine(changes)
        np.testing.assert_allclose(bank.fields[0].output[3], 9.)
        np.testing.assert_allclose(bank.tracer.coeff[1], -3.)
        np.testing.assert_array_equal(bank.session.base.coeff[1], -1.)
        self.assertIsNone(bank.factors(up, model.down))
        self.assertIsNone(bank.factors(*model._setting("OL", 1.1)))
        self.assertIsNone(bank.factors(up, down | {"extra": 1.}))
        self.assertIsNone(bank.factors(up | {"probe_hpol_hexapole_y": .2}, down))
        with self.assertRaises(ValueError):
            bank.factors(up | {"objective_lens/b": 1.}, down)
        bank.discard("OL")
        self.assertFalse(bank.used)
        self.assertIsNone(bank.factors(up, down))

    def test_reject_pole_tag_changes_and_yield_to_new_input(self):
        model, bank = self.make_bank()
        bank.session.base.hexes[2, 0] = 3.
        bank.capture("P1", .01)
        self.assertFalse(bank.basis)
        bank.column.inner[0] = 1.
        bank.capture("HPOL Y", .001)
        bank.valid.add("HPOL Y")
        with self.assertRaises(InterruptedError):
            bank.trace(*model._setting("HPOL Y", -.099), lambda: True)

    def test_wide_range_requires_additional_margin_on_each_changed_drive(self):
        model, bank = self.make_bank()
        truth = dict(upstream=np.zeros((2, 3, 2)), xy_mm=np.zeros((2, 4, 2)),
                     exit_state=np.zeros((2, 4)))
        for name in ("C1", "C2", "OL"):
            bank.column.inner[0] += .01
            if name == "OL":
                bank.session.base.coeff[0] = .5
            bank.capture(name, .01)
            bank.validate(name, truth, truth)
        up, down = model._setting("OL", 1.3)
        for name, value in (("C1", .9), ("C2", 1.25)):
            up.update({k: v for k, v in model._setting(name, value)[0].items() if model.up[k] != v})
        terms = bank.factors(up, down)
        self.assertEqual({k for k, *_ in terms[0]}, {"C1", "C2", "OL"})
        self.assertEqual([k for k, *_ in terms[1]], ["OL"])
        self.assertIsNone(bank.factors(*model._setting("OL", 2.01)))
        self.assertIsNone(bank.factors(*model._setting("OL", 0.)))
        # A valid check with too little headroom must retain its narrow limit.
        for key, index, value in (("upstream", (0, -1, 0), 1.e-10),
                                  ("xy_mm", (0, 2, 1), 1.e-5),
                                  ("exit_state", (1, 2), 1.e-8)):
            predicted = truth | {key: truth[key].copy()}
            predicted[key][index] = value
            bank.validate("C2", predicted, truth)
            self.assertIsNone(bank.factors(up, down))
            self.assertIsNotNone(bank.factors(*model._setting("C2", .93)))
            bank.validate("C2", truth, truth)
            self.assertIsNotNone(bank.factors(up, down))
        bank.discard("C2")
        self.assertNotIn("C2", bank.limits)
        self.assertIsNone(bank.factors(up, down))

    def test_intercepts_keep_ids_and_skip_relay_for_lost_rows(self):
        model, bank = self.make_bank()
        s, c, t = bank.session, bank.column, bank.tracer
        s.ids = np.array([3, 7, 9])
        c.initial = np.zeros((3, 4))
        c.initial[:, 2] = [.00015, 0., .00025]
        c.initial[1, 0] = 1.e-6
        c.energies = np.arange(3.) + 300000.
        s.original = c.initial, c.energies, np.zeros((3, 4, 2), np.float32)
        c.pool = None
        c.mesh = {"z": np.arange(3.)}
        c.aperture2, c.obs = np.full(2, .0002**2), np.arange(3)
        c.r, c.factor, c.vector = [0., .01], 1., False
        t.z, t.obs = np.arange(4.), np.arange(4)
        c.inner[0, 15] = .1  # The y**5 field is zero along all three rays.
        bank.capture("C1", .01)
        bank.valid.add("C1")
        path = np.zeros((3, 3, 2))
        path[0, 2:] = path[2, 1:] = np.nan
        path[0, 1, 0] = .00015
        path[1, :, 0] = c.initial[1, 0]
        t.trace = Mock(return_value=SimpleNamespace(z_mm=t.z, hit=np.array([True]),
                                                   xy_mm=np.tile([.001, 0.], (1, 4, 1))))
        settings = model._setting("C1", 1.05)
        for _ in range(2):
            data = bank.trace(*settings, None)
            np.testing.assert_array_equal(data["source_ids"], s.ids)
            np.testing.assert_array_equal(data["hit"], [False, True, False])
            self.assertTrue(np.isnan(data["exit_state"][[0, 2]]).all())
            self.assertTrue(np.isnan(data["xy_mm"][[0, 2]]).all())
            np.testing.assert_allclose(data["upstream"][:, 1:], path*1000.)
            states, energies = t.trace.call_args.args
            np.testing.assert_allclose(states, [[.001, 0., 0., 0.]])
            np.testing.assert_array_equal(energies, c.energies[1:2])
        t.trace.reset_mock()
        c.aperture2[:] = .5e-6**2
        data = bank.trace(*model._setting("C1", .96), None)
        self.assertFalse(data["hit"].any())
        self.assertTrue(np.isnan(data["xy_mm"]).all())
        np.testing.assert_array_equal(data["z_mm"], t.z)
        # An off-axis replay request is not a physical interception.
        c.r[1] = .1e-6
        self.assertIsNone(bank.trace(*model._setting("C1", .97), None))
        s.allow_partial_preview = True
        for _ in range(2):
            pending = bank.trace(*model._setting("C1", .97), None)
            self.assertTrue(pending["pending"].all())
            self.assertTrue(np.isnan(pending["xy_mm"]).all())
            self.assertTrue(np.isfinite(pending["upstream"][:, 0]).all())
            self.assertFalse(pending["hit"].any())
        self.assertIsNone(bank.trace(*model._setting("C1", .96), None, checking="C1"))
        t.trace.assert_not_called()

    def test_column_check_requires_identical_fields_including_boundary(self):
        _, bank = self.make_bank()
        c = bank.column
        c.initial = np.zeros((1, 4))
        c.energies = np.array([300000.])
        c.mesh = {"z": np.arange(3.)}
        c.r, c.factor, c.vector = [0., .01], 1., False
        c.aperture2, c.obs = np.ones(2), np.arange(3)
        state = np.ones_like(c.initial)
        c.prefix = (1, state, np.full((1, 1, 2), 7.))
        with patch("tools.nanoprobe_total_field.live_fields._batch") as run:
            run.return_value = state, np.full(1, -1), np.zeros((1, 2, 2))
            bank.fields[0].output[3, 0, 0] = .02
            _, _, path = bank._column_trace("C3")
            self.assertIs(run.call_args.args[0], state)
            np.testing.assert_array_equal(path[:, :1], c.prefix[2])
            bank._column_trace(None)
            self.assertIs(run.call_args.args[0], c.initial)
            bank.fields[0].output[2, 0, 0] = -.0
            bank._column_trace("C3")
            self.assertIs(run.call_args.args[0], c.initial)

    def test_paired_column_checks_keep_independent_trajectories_and_verdicts(self):
        model, bank = self.make_bank()
        s = bank.session
        model.fields = bank
        s.ids = np.arange(16)
        model.reference = dict(hit=np.ones(16, bool), z_mm=np.arange(4.), source_ids=s.ids)
        s.original = (None, None, None)
        s.bundle.prepare_field = Mock(side_effect=lambda *_: s.bundle.inner.fill(.25))
        beams = [(np.full((16, 4), x), np.full(16, 300000.+i), np.zeros((16, 3, 2)))
                 for i, x in enumerate([.0001, .0002])]
        s.column = Mock(side_effect=beams*2)
        bank.trace = Mock(side_effect=beams*2)
        result = SimpleNamespace(xy_mm=np.zeros((64, 4, 2)), hit=np.ones(64, bool), z_mm=np.arange(4.))
        result.xy_mm[-1, -1, 0] = 1.
        bank.tracer.trace = Mock(return_value=result)
        model._check_pair(("C1", "C2"), lambda: False)
        self.assertEqual(model.prepared, {"C1"})
        self.assertEqual(set(bank.basis), {"C1"})
        states, energies = bank.tracer.trace.call_args.args
        np.testing.assert_allclose(states[:, 0], np.repeat([.1, .2], 32))
        np.testing.assert_array_equal(energies, np.repeat([300000., 300001.], 32))
        self.assertEqual(bank.tracer.trace.call_args.kwargs["keep"], 64)
        bank.tracer.trace.side_effect = InterruptedError
        with self.assertRaises(InterruptedError):
            model._check_pair(("C2", "C3"), lambda: False)
        self.assertEqual(model.checked, {"C1"})
        self.assertEqual(set(bank.basis), {"C1"})

    def test_current_interpolation_checked_on_opposite_numerical_paths(self):
        model, bank = self.make_bank()
        s = bank.session
        model.fields = bank
        truth = dict(upstream=np.zeros((2, 3, 2)), xy_mm=np.zeros((2, 4, 2)),
                     exit_state=np.zeros((2, 4)), hit=np.ones(2, bool),
                     z_mm=np.arange(4.), source_ids=np.arange(2))
        model.reference = truth
        s.original = (None, None, None)
        s.trace = Mock(return_value=truth)
        s.relay = SimpleNamespace(parts=["old"], update=Mock())
        s.bundle.prepare_field = Mock(side_effect=lambda *_: s.bundle.inner.fill(.25))
        bank.trace = Mock(return_value=truth)
        self.assertTrue(model.prepare(["OL"], lambda: False))
        self.assertFalse(s.relay.parts)
        self.assertEqual(s.relay.update.call_args.args[0]["OL"], .99)
        self.assertEqual(s.trace.call_args.args[1]["OL"], 1.01)
        self.assertEqual(bank.trace.call_args.kwargs["checking"], "OL")
        self.assertEqual(model.prepared, {"OL"})
        self.assertEqual(bank.limits["OL"], 100.)
        self.assertFalse(model.tables)
        self.assertIs(model.lookup(*model._setting("OL", 1.005)), truth)
        self.assertTrue(model.field_trace)
        # Reject a mismatched handoff and never publish a partial fit.
        bank.trace.return_value = truth | {"exit_state": np.ones((2, 4))}
        self.assertFalse(model._field_fit("C1", lambda: False))
        self.assertNotIn("C1", bank.basis)
        with self.assertRaises(InterruptedError):
            model._field_fit("C1", lambda: True)
        self.assertEqual(model.prepared, {"OL"})

    def test_selection_preserves_paired_ids_and_planes(self):
        s = object.__new__(LivePaths)
        s.ids = np.arange(64)
        s.plan = {"current_A": {}}
        s.original = np.zeros((64, 4)), np.ones(64), np.zeros((64, 4, 2))
        s.reference = {"source_ids": s.ids, "z_mm": np.arange(100), "xy_mm": np.zeros((64, 100, 2))}
        s.bundle = SimpleNamespace(initial=s.original[0], energies=s.original[1], prefix=object())
        s.relay = SimpleNamespace(states=s.original[0], parts=[object()])
        for invalid in ([], [-1], [64], [3, 2], [1, 1], [.3]):
            with self.assertRaises(ValueError):
                s.select_display(invalid)
        s.select_display([2, 3, 61])
        np.testing.assert_array_equal(s.ids, [2, 3, 61])
        np.testing.assert_array_equal(s.reference["source_ids"], s.ids)
        self.assertEqual(s.reference["xy_mm"].shape, (3, 100, 2))
        self.assertEqual(len(s.reference["z_mm"]), 100)
        self.assertEqual(s.bundle.initial.shape, (3, 4))
        self.assertIsNone(s.bundle.prefix)
        self.assertFalse(s.relay.parts)
