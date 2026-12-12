"""The candidate is separate from the solved excitation and the C1 control."""
import copy
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.relay import SCHEMA, reference, trial_currents, trial_table
from temsim.fem.profiles import default_c1_fem_profile, default_fem_profile, load_profile


class RelayTrialTests(unittest.TestCase):
    def setUp(self):
        self.normal = load_profile(default_fem_profile())
        self.trial = load_profile(default_fem_profile().with_name("relay-trial.json"))

    def test_bound_to_one_point_and_interpolation(self):
        base = copy.deepcopy(self.normal)
        updates = trial_currents(self.normal, self.trial)
        self.assertEqual(base, self.normal)
        self.assertNotEqual(updates["probe_tl12_lens"], base["current_A"]["probe_tl12_lens"])
        self.assertEqual(updates["objective_lens/physical-pack-4"], updates["objective_lens/physical-pack-5"])
        with self.assertRaisesRegex(ValueError, "different working point"):
            trial_currents(load_profile(default_c1_fem_profile()), self.trial)
        self.trial["reference"]["column_interpolation"] = "obsolete"
        with self.assertRaisesRegex(ValueError, "different working point"):
            trial_currents(self.normal, self.trial)

    def test_rejects_partial_series_upstream_and_nonfinite_edits(self):
        for row in ({"objective_lens/physical-pack-4": -11.},
                    {"objective_lens/physical-pack-4": -11., "objective_lens/physical-pack-5": -12.},
                    {"condenser_lens_1/physical-pack-0": 2.}, {"probe_tl12_lens": np.nan},
                    {"qpolx": True}, {"ac/0/x": 1.}):
            with self.subTest(row=row), self.assertRaises(ValueError):
                trial_currents(self.normal, dict(self.trial, current_A=row))

    def test_overlapping_winding_deltas_add_once_to_an_immutable_table(self):
        p = self.normal
        p["current_A"] = {"qpolx": 1., "qpoly": -2.}
        trial = dict(schema=SCHEMA, reference=reference(p), current_A={"qpolx": 2., "qpoly": 1.})
        table = dict(field_sha=p["solution_sha256"], polar_field_T=np.array([1., 2., 3.]))
        records = {
            "qpolx": dict(current_a=1., column=dict(start=0, stop=2, key="x")),
            "qpoly": dict(current_a=-2., column=dict(start=1, stop=3, key="y")),
        }
        receipt = {"hard_edge_lens": {"contributions": records}}
        with (patch("temsim.fem.relay.validate_active_fem_profile", return_value=receipt),
              patch("temsim.fem.relay.input_file"),
              patch("temsim.fem.relay.load_profile", return_value={"current_A": p["current_A"]}),
              patch("temsim.fem.relay.np.load") as archive):
            archive.return_value.__enter__.return_value = {"x": np.array([1., 3.]), "y": np.array([-1., -2.])}
            out = trial_table(p, table, trial)
            np.testing.assert_array_equal(table["polar_field_T"], [1., 2., 3.])
            np.testing.assert_array_equal(out["polar_field_T"], [2., 6.5, 6.])
            with self.assertRaisesRegex(ValueError, "original linear"):
                trial_table(p, out, trial)
            records["qpolx"]["gun"] = {}
            with self.assertRaisesRegex(ValueError, "column-only"):
                trial_table(p, table, trial)
