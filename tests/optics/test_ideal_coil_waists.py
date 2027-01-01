"""Independent checks for the Ideal Coil field and recorded-envelope diagnostic."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from temsim.physics.annular_coil_potential import AnnularCoilPotential
from tools.nanoprobe_total_field import diagnose_coil_waists as audit


class CoilFieldChecks(unittest.TestCase):
    def test_signed_winding_on_axis_and_binned_integral(self):
        pack = AnnularCoilPotential("test", .04, .066, .145, -923086.5, 1.469, quadrature_order=32)
        edges = np.array([1350., 1396.5, 1469., 1541.5, 1567.])
        z_m = edges*.001
        np.testing.assert_allclose(audit.uniform_annulus_bz(pack, z_m),
                                   pack.axial_derivatives_numpy(z_m)[0], rtol=1.e-11)
        # Numerically integrate the continuous annulus rather than using
        # the primitive of the individual loops in integrated_packs.
        nodes, weights = np.polynomial.legendre.leggauss(32)
        width = np.diff(edges)
        z = edges[:-1, None] + width[:, None]*(nodes+1.)/2.
        expected = width*(audit.uniform_annulus_bz(pack, z*.001) @ weights)/2.
        np.testing.assert_allclose(audit.integrated_packs([pack], edges), expected, rtol=1.e-11)

    def test_series_current_control_counts_both_sides_of_specimen(self):
        lo, _, hi = audit.EDGES[2:5]
        z = np.linspace(lo, hi, 251)
        rows = audit.objective_control(z, np.ones_like(z), np.zeros_like(z),
                                       {"off": 0., "on": np.pi/90.}, 1.,
                                       installed_reference=(4., np.full_like(z, .01)))
        self.assertEqual(rows["installed_reference"]["current_a"], 4.)
        self.assertEqual(rows["installed_reference"]["objective_peak_abs_t"], .01)
        self.assertIsNone(rows["off"]["shortest_local_half_turn_mm"])
        self.assertEqual(rows["on"]["zeros_before_specimen"], 3)
        self.assertEqual(rows["on"]["zeros_after_specimen"], 3)

    def test_installed_control_restores_uniform_objective_without_changing_capture(self):
        from copy import deepcopy
        from temsim.coil_projector import _initialize_sections
        from temsim.editable_optics import set_coil_current

        state = audit.setup("installed")
        key = audit.OBJECTIVE
        z = np.array([1469., 1599.2, 1729.4])
        original = audit.axis_fields(state, z)[0][key]
        _initialize_sections(state, key, (1., -.5))
        set_coil_current(state, key, 11.)
        before = deepcopy((state.ideal_coil_inputs, state.lens_field_map_descriptors))
        reference = audit.installed_objective(state, z)
        np.testing.assert_allclose(reference, original, rtol=1.e-12)
        self.assertEqual((state.ideal_coil_inputs, state.lens_field_map_descriptors), before)
        active = audit.axis_fields(state, z)[0][key]
        self.assertFalse(np.allclose(active/active[0], reference/reference[0]))

    def test_signed_phase_lower_estimate(self):
        self.assertAlmostEqual(audit.larmor_factor(300.), .238020683, places=8)
        # Each adjustable winding offsets two bins equally. The minimum L1
        # norm is the sum of absolute differences in the two pairs, 2 + 7.
        drives = np.array([[1., 0.], [1., 0.], [0., 1.], [0., 1.]])
        fixed = np.array([1., 3., -2., 5.])
        weights = audit.field_witness(drives, fixed)
        self.assertLessEqual(np.max(np.abs(weights)), 1.)
        np.testing.assert_allclose(weights @ drives, 0., atol=1.e-13)
        self.assertAlmostEqual(weights @ fixed, 9.)
        for currents in ([-2., 1.], [10., -10.], [0., 0.]):
            self.assertLessEqual(weights @ fixed, np.sum(abs(fixed+drives @ currents))+1.e-13)
        with self.assertRaisesRegex(ValueError, "independent"):
            audit.field_witness(drives[:, [0, 0]], fixed)


class RecordedEnvelopeChecks(unittest.TestCase):
    def setUp(self):
        self.z = np.array([450., 450., 500., 550., 650., 700., 765., 810., 950., 1320., 1599.2])
        self.weights = np.array([1., 3., 4.])

    def paths(self, radius):
        # Common drift and a rotating separation test that only the
        # centred 2D radial distribution contributes to the result.
        z = self.z
        xy = np.c_[np.cos(z), np.sin(z)]*np.asarray(radius)[:, None]
        center = np.c_[z/50., -z/100.]
        return [np.c_[center+xy, z], np.c_[center-xy, z], np.c_[center*10., z][:-1]]

    def test_weighted_cohort_intervals_and_duplicate_handoff(self):
        r = np.array([4., 4., .1, 3., .2, 4., 4., .3, 4., 4., 4.])
        report, (z, rms, minima) = audit.observed_waists(self.paths(r), self.weights, 450., 1599.2)
        self.assertEqual(report["display_rays"], 2)
        self.assertEqual(report["minima_per_interval"], [2, 1, 0])
        np.testing.assert_array_equal(z, self.z[1:])
        np.testing.assert_array_equal(z[minima], [500., 650., 810.])
        np.testing.assert_allclose(rms, r[1:]*np.sqrt(.75))

    def test_rotation_alone_produces_no_waists_and_grids_must_match(self):
        paths = self.paths(np.ones_like(self.z))
        report, _ = audit.observed_waists(paths, self.weights, 450., 1599.2)
        self.assertEqual(report["total"], 0)
        paths[1][3, 2] += .2
        with self.assertRaisesRegex(ValueError, "common"):
            audit.observed_waists(paths, self.weights, 450., 1599.2)
        report, curve = audit.observed_waists(paths[:1], self.weights[:1], 450., 1599.2)
        self.assertFalse(report["measurable"])
        self.assertIsNone(curve)

    def test_camera_segment_extends_past_retracted_bf(self):
        z = np.array([450., 1599.2, 1800., 2874.15, 2900., 2986.65])
        p = np.column_stack(([3., 2., 1., 3., .1, 4.], np.zeros_like(z), z))
        paths = [p, p*[-1., 1., 1.]]
        report, _ = audit.observed_waists(paths, self.weights[:2], 1599.2, z[-1])
        self.assertEqual(report["minima_z_mm"], [1800., 2900.])
        self.assertEqual(report["edges_mm"], [1599.2, 1860., 2986.65])
        self.assertEqual(report["minima_per_interval"], [1, 1])

    def test_display_identifiers_match_the_detector_census(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        points = np.vstack(self.paths(np.ones_like(self.z))[:2])
        np.savez(folder/"paths.npz", points=points, offsets=[0, len(self.z), len(points)],
                 source_id=[10, 3], component=["df", "bf"])
        np.savez(folder/"electrons.npz", source_id=[3, 10, 7], component=["bf", "df", "bf"],
                 sample=np.zeros((3, 6)), weight=self.weights)
        meta = dict(method="coil", illumination="nano_probe", count=3, specimen=3, request_sha256="test",
                    detectors=dict(df=1, bf=2), **{name+"_sha256": sha256((folder/(name+".npz")).read_bytes()).hexdigest()
                                                  for name in ("paths", "electrons")})
        (folder/"result.json").write_text(json.dumps(meta), encoding="utf8")
        report, _ = audit.measure(folder, "nano_probe")
        self.assertEqual(report["displayed"], 2)
        self.assertEqual(report["detectors"], {"df": 1, "bf": 2})
        meta["detectors"]["bf"] = 1
        (folder/"result.json").write_text(json.dumps(meta), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "Detector counters"):
            audit.measure(folder, "nano_probe")
