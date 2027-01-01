"""Independent checks for the Ideal Coil field and detector audit."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import coil_gradient_audit as audit


class GradientChecks(unittest.TestCase):
    def test_equal_unsigned_ampere_turn_budget_retains_net_polarity(self):
        # A negative master can drive a positive net current through reversed cells.
        reference = dict(net_ampere_turns=-120.)
        active = dict(master_current_a=-6., absolute_ampere_turns=240., net_ampere_turns=40.)
        self.assertEqual(audit.uniform_ratio(reference, active), -2.)
        active["net_ampere_turns"] = 0.
        self.assertEqual(audit.uniform_ratio(reference, active), 2.)
        active["absolute_ampere_turns"] = 0.
        self.assertEqual(audit.uniform_ratio(reference, active), 0.)

    def test_group_and_total_derivatives_include_cross_terms(self):
        z = np.arange(7.)
        fields = np.zeros((13, 2, len(z)))
        fields[8] = [z, np.full(len(z), 1000.)]  # T, T per metre
        fields[9] = -fields[8]
        rows = audit.profile(z, fields, 2., 2., 4.)
        for zone in rows.values():
            if isinstance(zone, dict):
                self.assertEqual(zone["total"]["peak_abs_dk2_per_mm3"], 0.)
        self.assertEqual(rows["after_specimen"]["group_only"]["peak_abs_dk2_per_mm3"], 32.)
        self.assertEqual(rows["relay"]["group_only"]["peak_abs_gradient_t_per_m"], 1000.)
        fields[9] *= -1.
        result = audit.profile(z, fields, 2., 2., 4.)
        self.assertEqual(result["after_specimen"]["total"]["peak_abs_dk2_per_mm3"], 128.)

    def test_objective_requires_mirror_geometry_and_current(self):
        def ring(z):
            return SimpleNamespace(registration=SimpleNamespace(origin_array_m=np.zeros(3)),
                center_z_m=z, inner_radius_m=.04, outer_radius_m=.066,
                length_m=.145, ampere_turns=8700.)

        definition = dict(windings=[dict(interval_turn_counts=[580, 580])], current_a=15.)
        owner = SimpleNamespace(coils=[ring(1.4), ring(1.8)],
                                provenance={"winding_current_definition": definition})
        self.assertEqual(audit.objective_pairs(owner, 1600.)["matched_annuli_per_side"], 1)
        owner.coils[1].ampere_turns *= -1
        with self.assertRaisesRegex(ValueError, "mirrored"):
            audit.objective_pairs(owner, 1600.)
        owner.coils[1] = ring(1.8)
        cell = dict(inner_radius_m=.04, outer_radius_m=.066, turn_count=580,
                    current_a=15., current_ratio=1.)
        owner.provenance["internal_current_distribution"] = dict(cells=[
            dict(cell, start_z_mm=1350., end_z_mm=1450.),
            dict(cell, start_z_mm=1750., end_z_mm=1850.)])
        audit.objective_pairs(owner, 1600.)
        owner.provenance["internal_current_distribution"]["cells"][0]["turn_count"] -= 1
        with self.assertRaisesRegex(ValueError, "mirrored"):
            audit.objective_pairs(owner, 1600.)


class AcceptanceChecks(unittest.TestCase):
    def setUp(self):
        self.geometry = SimpleNamespace(rows=[("tube", None), ("aperture", None)],
            axial_lower_m=np.array([.001, .002]), axial_upper_m=np.array([.004, .002]),
            radii_mm=np.array([3., 1.]), origins_mm=np.zeros((2, 3)), aperture=[False, True],
            native=[True, True])

    def test_closest_approaches_remain_separate_and_keep_ids(self):
        z = np.arange(1., 5.)
        x = np.array([[2., 0.], [0., .9], [.5, 0.], [0., .2]])*.001
        y = np.zeros_like(x)
        rows = {}
        audit.update_margins(rows, self.geometry, z, x, y, [11, 7], 4.)
        audit.update_margins(rows, self.geometry, z, x*.5, y, [2, 1], 4.)
        self.assertEqual(rows[0]["kind"], "bore")
        self.assertEqual(rows[1]["kind"], "aperture")
        self.assertAlmostEqual(rows[0]["sampled_clearance_mm"], 1.)
        self.assertAlmostEqual(rows[1]["sampled_clearance_mm"], .1)
        self.assertEqual((rows[0]["id"], rows[1]["id"]), (11, 7))

    def test_full_census_validates_every_replayed_termination(self):
        def transport(state, plan, phase, incident):
            n = len(phase)
            x = np.zeros((4, n))
            x[1, 0] = .0001
            z = np.arange(1., 5.)
            labels = np.array(["camera"]*(n-1)+["tube"])
            return None, np.zeros(n, bool), np.r_[np.full(n-1, 4.), 3.], labels, z, x, x

        s = SimpleNamespace(sample=SimpleNamespace(z_mm=1.), camera=SimpleNamespace(z_mm=4., key="camera"),
                            beam_voltage_kv=300.)
        terminals = np.array([[0., 0., 4.], [0., 0., 3.], [0., 0., .5]])
        data = dict(source_id=np.array([10, 20, 30]), sample=np.zeros((3, 6)), weight=np.array([.2, .3, .5]),
                    component=np.array(["camera", "tube", "pre"]), terminal_mm=terminals)
        data["sample"][-1] = np.nan
        plan = SimpleNamespace(unified_runtime=SimpleNamespace(geometry=object()))
        with patch.object(audit, "_plan", return_value=plan), patch.object(audit, "_transport", transport), \
                patch.object(audit, "_landmarks", return_value=[["P1", 2.], ["P2", 2.5]]), \
                patch("temsim.physics.particle_sections.section_limits", return_value=(0., 4.)), \
                patch("temsim.physics.instrument_magnetic.active_column_events", return_value=()), \
                patch("temsim.physics.unified_particle_contacts.compile_contact_geometry", return_value=self.geometry):
            row = audit.projection(s, 3, data, True)
            self.assertEqual(row["losses"], {"tube": 1})
            self.assertEqual(row["current_fraction"], .4)
            self.assertEqual(row["replay"]["replayed"], 2)
            self.assertEqual(row["replay"]["camera_cohort_rms_minima"], [])
            sizes = row["replay"]["projector_diameters"]
            self.assertAlmostEqual(sizes["P1"]["centroid_mm"][0], .1)
            self.assertAlmostEqual(sizes["P2"]["centroid_mm"][0], .05)
            self.assertAlmostEqual(sizes["P2"]["d100_mm"], 0., places=14)
            terminals[1, 0] = .5
            with self.assertRaisesRegex(ValueError, "endpoints"):
                audit.projection(s, 3, data, True)
