"""Checks on projector leakage measured in the original tip coordinate."""
import json
import unittest

import numpy as np

from tools.nanoprobe_total_field import coil_leakage as audit
from tools.nanoprobe_total_field.search_coil_spherical import cancellation_rows


class LeakageTests(unittest.TestCase):
    def setUp(self):
        self.z = np.array([0., 200., 450., 1200., 1599.2])

    def test_independent_current_error_is_distinct_from_common_scaling(self):
        budget = audit.ratio_error_budget([3., -5., 2.])
        self.assertEqual(budget["common_delta_bound_nt"], 0.)
        self.assertAlmostEqual(budget["independent_delta_bound_nt"], 1.)
        with self.assertRaises(ValueError):
            audit.ratio_error_budget([1., np.nan])

    def test_station_constraints_survive_separate_master_adjustments(self):
        sizes = [10, 6, 9, 6, 9]
        response = np.random.default_rng(153).normal(size=(sum(sizes), 3))
        rows = cancellation_rows(response, sizes)
        np.testing.assert_allclose(rows @ rows.T, np.eye(6), atol=1.e-14)
        seed = np.arange(len(response), dtype=float)
        currents = seed-rows.T @ (rows @ seed)
        np.testing.assert_array_equal(currents[:25], seed[:25])
        for sl, master in ((slice(25, 31), -.42), (slice(31, 40), .745)):
            self.assertGreater(np.linalg.norm(currents[sl]), .1)
            np.testing.assert_allclose(master*currents[sl] @ response[sl], 0., atol=1.e-12)
        with self.assertRaises(ValueError):
            cancellation_rows(np.ones_like(response), sizes)

    def test_installed_projector_fields_are_small_over_the_whole_incident_axis(self):
        from tools.nanoprobe_total_field.diagnose_coil_waists import setup
        from temsim import input_io

        z = np.r_[np.arange(0., 1599.2, 2.), 1599.2]
        pair = []
        for mode in audit.MODES:
            state = setup("nano_probe", projection=mode)
            with input_io.input_scope(state, inherit=False):
                fields, _ = audit.signed_fields(state, z)
            by_lens = audit.channels(fields[:, 0]*1.e9)
            self.assertLess(np.max(np.abs(by_lens["P1"])), 3.30 if mode == "imaging" else 1.16)
            self.assertLess(np.max(np.abs(by_lens["P2"])), .94 if mode == "imaging" else .74)
            pair.append(by_lens["all_projectors"])
        delta = pair[1]-pair[0]
        self.assertLess(np.max(np.abs(delta)), 2.33)
        self.assertLess(abs(delta[-1]), .01)

    def test_both_intervals_keep_sign_and_include_their_edges(self):
        row = audit.metrics(self.z, np.array([-7., 3., -6., 5., 4.]))
        self.assertEqual(row["tip_to_specimen"]["peak_abs_ut"], 7.)
        self.assertEqual(row["tip_to_specimen"]["peak_z_mm"], 0.)
        self.assertEqual(row["exit_to_specimen"]["signed_at_peak_ut"], -6.)
        self.assertEqual(row["exit_to_specimen"]["peak_z_mm"], 450.)
        self.assertEqual(row["exit_to_specimen"]["max_ut"], 5.)
        self.assertEqual(row["specimen_ut"], 4.)

    def test_require_original_landmarks_and_finite_values(self):
        for axis in (self.z[1:], self.z[:-1], self.z[::-1], np.delete(self.z, 2)):
            with self.assertRaises(ValueError):
                audit.metrics(axis, np.ones_like(axis))
        with self.assertRaises(ValueError):
            audit.metrics(self.z, self.z*np.nan)

    def captures(self):
        def request(mode, scale):
            windings = {key: dict(geometry_sha256=key, turns=580, source_annuli=1) for key in audit.KEYS}
            fields = np.zeros((len(windings), len(self.z)))
            dl, il, p1, p2 = (fields[audit.KEYS.index(k)] for k in audit.PROJECTORS)
            p1[:] = scale*np.array([0., -1., -1., 3., 2.])
            p2[:] = -p1
            if mode == "diffraction":
                p2[-1] -= 4.*scale
                dl[-1] += scale
            return dict(illumination="nano_probe", windings=windings), fields

        return {case: {mode: request(mode, scale) for mode in audit.MODES}
                for case, scale in (("baseline", 1.), ("active", .25))}

    def test_switch_subtracts_signed_values_before_finding_extrema(self):
        report, _ = audit.compare(self.z, self.captures())
        json.dumps(report, allow_nan=False)
        active = report["active"]
        self.assertEqual(active["imaging"]["P1_P2"]["tip_to_specimen"]["peak_abs_ut"], 0.)
        self.assertEqual(active["imaging"]["P1"]["tip_to_specimen"]["peak_abs_ut"], .75)
        change = active[audit.SWITCH]
        self.assertEqual(change["P1_P2"]["specimen_ut"], -1.)
        self.assertEqual(change["all_projectors"]["specimen_ut"], -.75)
        reduction = report["tip_to_specimen_peak_reduction_percent"]
        self.assertEqual(reduction[audit.SWITCH]["P2"], 75.)
        self.assertIsNone(reduction[audit.SWITCH]["P1"])

    def test_reject_mismatched_geometry_or_illumination(self):
        for prop in ("geometry_sha256", "turns", "source_annuli"):
            jobs = self.captures()
            jobs["active"]["imaging"][0]["windings"][audit.PROJECTORS[-1]][prop] = None
            with self.assertRaisesRegex(ValueError, prop):
                audit.compare(self.z, jobs)
        jobs = self.captures()
        jobs["baseline"]["diffraction"][0]["illumination"] = "micro_probe"
        with self.assertRaisesRegex(ValueError, "Illumination"):
            audit.compare(self.z, jobs)

    def test_allow_rematched_incident_fields_only_between_designs(self):
        jobs = self.captures()
        values = jobs["active"]["imaging"][1]
        values[0] = 5.
        with self.assertRaisesRegex(ValueError, "switch"):
            audit.compare(self.z, jobs)
        jobs["active"]["diffraction"][1][0] = 5.
        audit.compare(self.z, jobs)
