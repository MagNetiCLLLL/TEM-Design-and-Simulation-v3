"""Post-specimen beam waists and angular conjugates are independent measurements."""
from types import SimpleNamespace
import unittest

import numpy as np

from temsim.fem.projector_crossovers import _accumulate, _survey, _waists, trace_with_crossovers, validate_survey
from temsim.fem.projector_transport import ProjectionPaths
from tools.nanoprobe_total_field.projector_crossovers import check_comparison, sampling_check


class ProjectionCrossovers(unittest.TestCase):
    def setUp(self):
        self.z = np.linspace(0., 10., 51)
        self.p = np.array([[1., 0.], [-1., 0.], [0., 1.], [0., -1.]])
        self.w = np.array([1., 1., 2., 2.])
        self.hit = np.ones(4, bool)

    def test_larmor_rotation_and_centroid_drift_do_not_make_crossovers(self):
        theta = self.z*2.
        rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
        rotated = np.einsum("ijk,nj->nki", rotation, self.p)
        for scale, expected in ((1., []), ((self.z-2.31)*(self.z-7.62), [2.31, 7.62])):
            xy = rotated*np.broadcast_to(scale, self.z.shape)[None, :, None]
            xy[:, :, 0] += .1*self.z
            sums = np.zeros((len(self.z), 7))
            _accumulate(sums, xy, self.w, self.hit, self.p)
            result = _survey(self.z, sums, self.p, self.w, self.hit, theta)
            self.assertEqual(result["count"], len(expected))
            np.testing.assert_allclose(result["inversion_z_mm"], expected, atol=.01)
            np.testing.assert_allclose([r["z_mm"] for r in result["waists"]], expected, atol=.01)

    def test_reject_shallow_wiggles_one_axis_focus_and_single_step_dip(self):
        for reason, x, y in [
            ("shallow", 1.+.005*(self.z-5.)**2, 1.+.005*(self.z-5.)**2),
            ("directional", (self.z-5.)**2, np.ones_like(self.z)),
            ("insufficient", 1.-.9*np.exp(-((self.z-5.)/.25)**2)+.02*np.cos(3*(self.z-5.)),
             1.-.9*np.exp(-((self.z-5.)/.25)**2)+.02*np.cos(3*(self.z-5.))),
        ]:
            covariance = np.zeros((len(x), 2, 2))
            covariance[:, 0, 0], covariance[:, 1, 1] = x, y
            main, others, _ = _waists(self.z, covariance, [])
            self.assertFalse(main)
            self.assertTrue(any(reason in row["reason"] for row in others))

    def test_blocks_keep_display_ids_and_exclude_all_losses_from_moments(self):
        # The fifth particle turns around and the sixth misses the detector.
        z = self.z
        states = np.zeros((6, 4))
        states[:4, 2:] = self.p
        states[:, 0] = np.arange(6)
        xy = np.zeros((6, len(z), 2))
        xy[:4] = self.p[:, None, :]*(z[None, :, None]-4.235)
        xy[4:, :, :] = np.nan
        xy[5] = 100.
        tracer = SimpleNamespace(z=z, obs=np.arange(len(z)), sample_bz_t=0.,
                                 field_samples=(z, None, np.zeros((len(z), 2))))

        def trace(p, energy, keep, check_turns):
            ids = p[:, 0].astype(int)
            self.assertEqual(keep, len(p))
            self.assertTrue(check_turns)
            checks = tuple(dict(index=int(i)) for i in np.flatnonzero(ids == 4))
            return ProjectionPaths(z, xy[ids], xy[ids, -1], np.where(ids == 4, -3, -1),
                                   ids < 4, np.where(ids == 4, 6., z[-1]), checks)

        tracer.trace = trace
        for batch in (1, 3, 6):
            paths, report = trace_with_crossovers(tracer, states, 300000., np.r_[self.w, 100., 100.],
                                                  dict(energy_ev=300000.), keep=5, batch=batch)
            self.assertEqual(report["count"], 1)
            self.assertEqual(report["rays"], 4)
            self.assertEqual(report["current_pA"], 6.e6)
            self.assertAlmostEqual(report["waists"][0]["z_mm"], 4.235)
            self.assertAlmostEqual(report["waists"][0]["inversion_z_mm"], 4.235)
            np.testing.assert_allclose(sampling_check(report)["half_sampling_z_shift_mm"], [[0., 0.]], atol=1.e-12)
            self.assertEqual(paths.turn_checks[0]["index"], 4)
            np.testing.assert_array_equal(paths.xy_mm, xy[:5])
            np.testing.assert_array_equal(paths.hit, np.arange(6) < 4)
            receipt = dict(post_crossovers=report, detector_pA=report["current_pA"])
            validate_survey(receipt, z, paths.hit, np.r_[self.w, 100., 100.])
            report["waists"][0]["z_mm"] += 2.
            with self.assertRaisesRegex(ValueError, "Misregistered"):
                validate_survey(receipt, z, paths.hit, np.r_[self.w, 100., 100.])

    def test_detector_only_focus_is_not_an_internal_crossover(self):
        xy = self.p[:, None, :]*(self.z[None, :, None]-self.z[-1])
        sums = np.zeros((len(self.z), 7))
        _accumulate(sums, xy, self.w, self.hit, self.p)
        report = _survey(self.z, sums, self.p, self.w, self.hit, np.zeros_like(self.z))
        self.assertEqual(report["count"], 0)
        self.assertFalse(report["inversion_z_mm"])
        hit = np.array([True, False, False, False])
        report = _survey(self.z, sums, self.p, self.w, hit, np.zeros_like(self.z))
        self.assertEqual(report["status"], "UNRESOLVED")

    def test_comparison_rejects_mixed_projection_versions_even_for_identical_landings(self):
        for current in (False, True):
            records = [(dict(incident_landings_sha256="same", band_optimized=current), {}) for _ in range(3)]
            check_comparison(records)
            records[-1][0]["band_optimized"] = not current
            with self.assertRaisesRegex(ValueError, "calibration"):
                check_comparison(records)
