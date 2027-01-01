"""Check signed group-current accounting without reading historical results."""
from copy import deepcopy
import json
from types import SimpleNamespace
import unittest

import numpy as np

from tools.nanoprobe_total_field import coil_excitation_audit as audit


class GroupTests(unittest.TestCase):
    def test_weight_by_turns_and_keep_both_polarities(self):
        row = audit.excitation([2, 8], [8., -8.])
        self.assertEqual(row["group_currents_a"], [4., -1.])
        self.assertEqual(row["peak_group_a"], 4.)
        self.assertEqual(row["turn_rms_a"], 2.)
        self.assertEqual(row["absolute_ampere_turns"], 16.)
        self.assertEqual(row["net_ampere_turns"], 0.)

    def test_bad_turn_assignment_or_nonfinite_current(self):
        for turns, ni in (([], []), ([0], [2]), ([1, 2], [4]), ([1.2], [1]), ([1], [np.inf])):
            with self.subTest(turns=turns), self.assertRaises(ValueError):
                audit.excitation(turns, ni)

    def test_real_annuli_must_match_declared_cells(self):
        groups = [dict(winding_key="coil", interval_index=0, uniform_interval_collapsed=False,
                       start_z_mm=z, end_z_mm=z+10., inner_radius_m=.02, outer_radius_m=.04,
                       turn_count=5, current_ratio=i/10., current_a=i, ampere_turns=5*i)
                  for z, i in ((10., 3.), (20., -5.))]
        reg = SimpleNamespace(origin_array_m=np.zeros(3), rotation_array=np.eye(3))
        coils = [SimpleNamespace(registration=reg, center_z_m=z, length_m=.01,
                                 inner_radius_m=.02, outer_radius_m=.04, ampere_turns=ni)
                 for z, ni in ((.025, -25.), (.015, 15.))]
        owner = SimpleNamespace(coils=coils, provenance=dict(
            winding_current_definition=dict(total_turn_count=10, current_a=10.),
            internal_current_distribution=dict(cells=groups)))
        partition, stats = audit.winding(owner)
        self.assertEqual([p["turns"] for p in partition], [5, 5])
        self.assertEqual(stats["group_currents_a"], [3., -5.])
        self.assertEqual(stats["master_current_a"], 10.)
        self.assertEqual(stats["peak_group_a"], 5.)
        coils[0].ampere_turns = 25.
        with self.assertRaisesRegex(ValueError, "excitation"):
            audit.winding(owner)
        coils[0].ampere_turns = -25.
        coils[0].center_z_m += .001
        with self.assertRaisesRegex(ValueError, "geometry"):
            audit.winding(owner)

    def test_installed_ideal_coil_profiles_match_field_currents(self):
        from temsim import input_io
        from temsim.physics.unified_field_runtime import get_unified_field_runtime
        from tools.nanoprobe_total_field.diagnose_coil_waists import setup

        state = setup("nano_probe", projection="imaging")
        with input_io.input_scope(state, inherit=False):
            owners = {r.source_id: r.potential for r in get_unified_field_runtime(state).snapshot.contributions}
            for name, key in audit.LENSES.items():
                with self.subTest(lens=name):
                    owner = owners[key]
                    groups, stats = audit.winding(owner)
                    turns = sum(g["turns"] for g in groups)
                    self.assertEqual(turns, owner.provenance["winding_current_definition"]["total_turn_count"])
                    self.assertAlmostEqual(stats["absolute_ampere_turns"],
                                           sum(abs(c.ampere_turns) for c in owner.coils))
                    self.assertLessEqual(stats["turn_rms_a"], stats["peak_group_a"])


class ComparisonTests(unittest.TestCase):
    def setUp(self):
        record = dict(request_sha256="identity", illumination="nano_probe",
                      geometry_sha256={"OL": "layout"}, groups={"OL": [{"turns": 1}]},
                      lenses={name: audit.excitation([1, 2], [0., 0.]) for name in audit.LENSES})
        self.jobs = {k: {m: deepcopy(record) for m in audit.MODES} for k in audit.CASES}

    def test_peak_and_turn_weighted_metrics_can_move_in_opposite_directions(self):
        self.jobs["baseline"]["imaging"]["lenses"]["P1"] = audit.excitation([1, 2], [-10., 0.])
        self.jobs["active"]["imaging"]["lenses"]["P1"] = audit.excitation([1, 2], [-8., 16.])
        self.jobs["active"]["diffraction"]["lenses"]["P1"] = audit.excitation([1, 2], [9., -2.])
        report = audit.compare(self.jobs)
        json.dumps(report, allow_nan=False)
        self.assertEqual(report["peak_per_group_across_modes_a"]["active"]["P1"], [9., 8.])
        self.assertAlmostEqual(report["reduction_percent"]["imaging"]["P1"]["peak_group_a"], 20.)
        self.assertLess(report["reduction_percent"]["imaging"]["P1"]["turn_rms_a"], 0.)
        self.assertIsNone(report["reduction_percent"]["diffraction"]["P1"]["turn_rms_a"])
        self.assertIn(dict(mode="imaging", lens="P1", metric="absolute_ampere_turns"), report["increases"])

    def test_same_windings_and_common_objective_required(self):
        for key, value in (("illumination", "micro_probe"), ("geometry_sha256", {"OL": "shifted"}),
                           ("groups", {"OL": [{"turns": 2}]})):
            jobs = deepcopy(self.jobs)
            jobs["active"]["diffraction"][key] = value
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                audit.compare(jobs)
        self.jobs["baseline"]["diffraction"]["lenses"]["OL"] = audit.excitation([1, 2], [1., 2.])
        with self.assertRaisesRegex(ValueError, "Objective"):
            audit.compare(self.jobs)
