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

    def normal_trial(self):
        added = ("condenser_lens_3/physical-pack-2", "adapter_lens", "probe_tl21_lens", "probe_tl22_lens")
        values = self.trial["current_A"] | {k: self.normal["current_A"][k] + .01 for k in added}
        return dict(self.trial, normal_geometry="installed-100um-v1", current_A=values)

    def test_normal_fit_requires_explicit_version_and_complete_downstream_settings(self):
        trial = self.normal_trial()
        updates = trial["current_A"]
        before = copy.deepcopy(self.normal)
        self.assertEqual(trial_currents(self.normal, trial), updates)
        self.assertEqual(self.normal, before)
        self.assertEqual(len(updates), 16)
        for remove in updates:
            partial = {key: value for key, value in updates.items() if key != remove}
            with self.subTest(remove=remove), self.assertRaises(ValueError):
                trial_currents(self.normal, trial | dict(current_A=partial))
        for key in updates.keys() - self.trial["current_A"].keys():
            with self.subTest(extra=key), self.assertRaises(ValueError):
                trial_currents(self.normal, self.trial | dict(current_A={key: updates[key]}))
        for edits in (dict(normal_geometry="unknown"), dict(c2_aperture_um=60.),
                      dict(current_A=updates | {"objective_lens/physical-pack-5": -1.}),
                      dict(current_A=updates | {"probe_tl22_lens": np.nan}),
                      dict(current_A=updates | {"condenser_lens_2/physical-pack-1": 1.})):
            with self.subTest(invalid=edits), self.assertRaises(ValueError):
                trial_currents(self.normal, trial | edits)

    def test_normal_fit_rejects_changed_condenser_drives_electrodes_or_material(self):
        trial = self.normal_trial()
        for edits in (dict(c1_aperture_um=200.), dict(c2_aperture_um=60.), dict(c3_aperture_um=850.),
                      dict(refinement={"magnetic": {"material_model": "nonlinear"}}),
                      dict(current_A=self.normal["current_A"] | {"condenser_lens_1/physical-pack-0": -10.5}),
                      dict(current_A=self.normal["current_A"] | {"condenser_lens_2/physical-pack-1": .001})):
            with self.subTest(invalid=edits), self.assertRaises(ValueError):
                trial_currents(self.normal | edits, trial)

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
