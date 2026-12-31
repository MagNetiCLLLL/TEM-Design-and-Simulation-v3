"""Only the selected measurement can substantiate a resolution claim."""

import unittest
import numpy as np

from temsim.fem.si110 import doublet_evidence
from temsim.fem.probe_observation import vacuum_probe, direct_spot
from temsim.fem.probe_screen import assessment, screen, legacy_screen, verify_screen, incident_cone


def trace(mode, angle=.49):
    return dict(schema="temsim-population-trace-v1", illumination={"mode": mode},
                emitted=1310720, sample=1000000,
                geometric_probe=dict(sample=1000000, sample_pA=1100., alpha95_mrad=angle,
                                     d95_nm=2000., rms_radius_nm=400.))


class ModeTests(unittest.TestCase):
    def test_only_nanoprobe_diffraction_requests_the_si_test(self):
        for mode in ("nano_probe", "nano_probe_large_angle"):
            r = trace(mode, 30.)
            self.assertEqual(assessment(r, "diffraction")["task"], "nanoprobe_diffraction")
            self.assertFalse(assessment(r, "diffraction")["specimen_required"])
            self.assertEqual(assessment(r, "diffraction")["status"], "UNRESOLVED")
            self.assertEqual(assessment(r, "imaging")["task"], "vacuum_probe")
            self.assertFalse(assessment(r, "imaging")["specimen_required"])
            self.assertEqual(assessment(r, None)["status"], "MEASURED")
            self.assertNotIn("criteria", screen(r))

    def test_tem_uses_the_full_illumination_and_requires_spot_evidence(self):
        for angle, state in ((.4999, "MEASURED"), (.5, "MEASURED"), (30., "MEASURED"), (None, "UNRESOLVED")):
            r = trace("micro_probe", angle)
            d = assessment(r, "diffraction", "camera")
            self.assertEqual(d["alpha95_status"], state)
            self.assertEqual(d["angle_status"], "UNRESOLVED")
            self.assertEqual(d["status"], "UNRESOLVED")
            self.assertEqual(d["task"], "diffraction_spots")
            i = assessment(r, "imaging", "camera")
            self.assertEqual(i["task"], "hrtem")
            self.assertNotIn("angle_status", i)
        r["sample"] = 0
        self.assertEqual(assessment(r, "diffraction")["angle_status"], "UNRESOLVED")

    def test_tem_edge_includes_small_positive_current_tails(self):
        ray = np.zeros((5, 4))
        ray[:, 2] = np.array([-.6, -.3, .3, .6, 12.])*1.e-3
        cone = incident_cone(ray, [.01, .49, .49, .01, 0.])
        self.assertLess(cone["alpha95_mrad"], .5)
        self.assertEqual(cone["outside"], 2)
        self.assertAlmostEqual(cone["outside_current_fraction"], .02)
        report = trace("micro_probe", cone["alpha95_mrad"])
        report["incident_cone"] = cone
        self.assertEqual(cone["status"], "MEASURED")
        self.assertEqual(cone["reference_mrad"], .5)
        self.assertEqual(assessment(report, "diffraction")["angle_status"], "MEASURED")
        self.assertEqual(assessment(report, "diffraction")["status"], "UNRESOLVED")
        self.assertNotIn("angle_status", assessment(report, "imaging"))
        report["incident_cone"] = incident_cone(ray[1:3], [1., 1.])
        self.assertEqual(assessment(report, "diffraction")["angle_status"], "MEASURED")

    def test_partial_or_single_ray_tem_inputs_do_not_prove_parallel_illumination(self):
        r = trace("micro_probe", 0.)
        r["sample"] = r["geometric_probe"]["sample"] = 1
        for partial in (r, {"illumination": r["illumination"]}):
            self.assertEqual(assessment(partial, "diffraction")["angle_status"], "UNRESOLVED")
            self.assertEqual(assessment(partial, "imaging")["task"], "hrtem")

    def test_old_failure_is_authenticated_but_does_not_cross_modes(self):
        r = trace("nano_probe", 30.)
        r["geometric_screen"] = legacy_screen(r)
        self.assertEqual(r["geometric_screen"]["status"], "FAIL")
        self.assertTrue(verify_screen(r, "nano_probe"))
        self.assertEqual(assessment(r, "imaging")["status"], "UNRESOLVED")
        r["geometric_probe"]["d95_nm"] = 500.
        self.assertFalse(verify_screen(r, "nano_probe"))

    def test_detector_counts_override_geometric_size(self):
        frame = np.zeros((9, 9), dtype=int)
        self.assertEqual(doublet_evidence(frame)["status"], "UNRESOLVED")
        frame[4, 2:7] = [230, 63, 20, 71, 210]
        self.assertEqual(doublet_evidence(frame)["status"], "PASS")
        frame[4, 4] = 208
        self.assertEqual(doublet_evidence(frame)["status"], "UNRESOLVED")
        with self.assertRaises(ValueError):
            doublet_evidence(frame.astype(float))

    def test_common_ids_and_signed_rotation_separate_image_errors(self):
        obj = np.array([[1., 0.], [-1., 0.], [1.e5, 1.e6]])*1.e-6
        a = np.array([[0., -50000.], [50000., 0.]])
        out = obj @ a
        keep, weights = np.array([True, True, False]), np.array([1., 1., 100.])
        args = keep, weights, dict(status="PASS", xy_blocks=np.vstack((a, np.zeros_like(a))))
        data = vacuum_probe(obj, out, *args)
        self.assertAlmostEqual(data["receiver_um"]["d95"], 100.)
        self.assertAlmostEqual(data["back_projected_nm"]["d50"], 2.)
        self.assertAlmostEqual(data["projection_rms_nm"], 0.)
        out[0, 0] += .01
        self.assertGreater(vacuum_probe(obj, out, *args)["projection_rms_nm"], .1)
        self.assertEqual(direct_spot(out, ~keep & keep, weights)["status"], "UNRESOLVED")
