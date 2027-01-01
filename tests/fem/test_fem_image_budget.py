"""Independent checks of the signed FEM projection error budget."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.projector_geometry import ProjectorGeometry
from temsim.fem.projector_field import ProjectorField
from temsim.fem.projector_transport import ProjectorTransport
from tools.nanoprobe_total_field import fem_image_budget as budget


def drift():
    z, r = np.linspace(0., 8., 161), np.linspace(0., 1., 11)
    field = ProjectorField(z, ("OL",), np.zeros((len(z), 1)), np.ones(1), {}, r,
                           np.zeros((len(z), len(r), 1)))
    geometry = ProjectorGeometry(0., "camera", 8., 0., 1., 128, ((0., 8., 1., "bore"),), ())
    tracer = ProjectorTransport(field, geometry, dict(OL=0.))
    tracer.hexes = np.zeros((2*len(tracer.z)-1, 11))
    return tracer


class ProjectionBudgetTests(unittest.TestCase):
    def test_derivative_cancels_even_and_cubic_terms(self):
        matrix = np.random.default_rng(5).normal(size=(4, 4))
        derivative = budget.tangent(lambda p: p@matrix.T+p**2+3*p**3, h=.05)
        np.testing.assert_allclose(derivative, matrix, rtol=1.e-13)

    def test_relay_transfers_the_signed_error_in_both_axes(self):
        launch = np.array([[0., 0., 1., 2.]])
        a = np.eye(4)
        b = np.eye(4)
        b[:2, 2:] = [[0., 2.], [-3., 0.]]
        middle = launch + [0., 0., 3., -1.]
        end = middle@b.T+[.5, .7, 0., 0.]
        parts = budget.increments(launch, [middle, end], [a, b])
        np.testing.assert_allclose(parts[1], [[-2., -9.]])
        np.testing.assert_allclose(parts[2], [[.5, .7]])
        np.testing.assert_allclose(np.sum(parts, axis=0), end[:, :2])

    def test_drift_separates_linear_and_cubic_displacements_in_canonical_slope(self):
        cal = dict(mode="imaging", energy_ev=300000., rotation_rad=0., a=1.)
        result = budget.decompose(drift(), cal, [("Linear", 0.), ("Half", 4.), ("End", 8.)])
        # x = L*u/sqrt(1-u**2) gives C3 = L/2 and C5 = 3L/8.
        self.assertAlmostEqual(result["fits"]["9"]["C30_mm"], 4., places=6)
        self.assertAlmostEqual(result["fits"]["9"]["C50_mm"], 3., places=4)
        self.assertLess(result["closure_pm"], .001)
        for row in result["contributions"][1:]:
            self.assertAlmostEqual(row["fits"]["9"]["C30_mm"], 2., places=6)

    def test_camera_error_uses_rotation_current_and_id_not_archive_order(self):
        # Camera map rotates +90 deg and magnifies by two.
        specimen = dict(ray_ids=np.array([5, 7, 2]), current_uA=np.array([1., 3., 5.]),
                        end=np.array([[1., 0.], [0., 2.], [0., 0.]])*1.e-12)
        camera = dict(all_ids=np.array([2, 7, 5]), current_uA=np.array([5., 3., 1.]),
                      all_hit=np.array([False, True, True]),
                      final_mm=np.array([[np.nan, np.nan], [-8., 0.], [0., 2.]])*1.e-9)
        xy = [[0., 2.], [-2., 0.]]
        result = budget.matched_spot(specimen, camera, xy)
        self.assertEqual(result["hits"], 2)
        self.assertEqual(result["current_pA"], 4.e6)
        self.assertAlmostEqual(result["rms_pm"], np.sqrt(3.))
        camera["current_uA"][0] = 1.
        with self.assertRaisesRegex(ValueError, "weights"):
            budget.matched_spot(specimen, camera, xy)

    def test_refuse_duplicate_identifiers(self):
        ids = np.array([1, 1])
        with self.assertRaisesRegex(ValueError, "IDs"):
            budget.matched_spot({"ray_ids": ids}, {"all_ids": ids}, np.eye(2))

    def test_reject_unmatched_arrivals_prior_to_calibration(self):
        from pathlib import Path
        report = dict(illumination={"mode": "nano_probe"}, field_sha256="unit",
                      landings_sha256="first", sample=10)
        receipt = dict(projection_family="standard", incident_sha256="unit",
                       incident_landings_sha256="second", specimen_rays=10)
        with patch.object(budget, "mesh_ids"), patch.object(budget, "load_profile", return_value=receipt), \
                patch.object(budget.projector_mesh, "verify_receipt"), \
                patch.object(budget.projector, "trial_trace", return_value=(report, {})), \
                patch.object(budget.projector, "solve_projector") as solve:
            with self.assertRaisesRegex(ValueError, "matching"):
                budget.audit(Path("beam"), Path("projection"))
            solve.assert_not_called()

    def test_refuse_missing_multipoles_and_unordered_stations(self):
        tr = drift()
        with self.assertRaisesRegex(ValueError, "ordered"):
            budget.decompose(tr, {}, [("Linear", 0.), ("End", 8.), ("First", 4.)])
        tr.hexes = None
        with self.assertRaisesRegex(ValueError, "corrector"):
            budget.transfer(tr, 0, 1, np.zeros((1, 4)), 300000.)
