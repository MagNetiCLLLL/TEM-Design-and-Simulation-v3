"""Live field superposition keeps its own scratch and a verified set of rays."""

from types import SimpleNamespace
import unittest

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

    def make_bank(self):
        up = {v+"/a": 1. for v in LENSES.values()}
        up.update({"objective_lens/b": 1., "probe_hpol_hexapole_y": -.1})
        s = SimpleNamespace(
            plan={"current_A": up}, amps={"OL": 1., "P1": -2.},
            bundle=SimpleNamespace(inner=np.zeros((5, 21, 3))),
            base=SimpleNamespace(coeff=np.zeros((7, 2, 4)), hexes=np.zeros((7, 11))))
        model = LiveResponse(s, {})
        return model, DisplayFields(s, model)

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
