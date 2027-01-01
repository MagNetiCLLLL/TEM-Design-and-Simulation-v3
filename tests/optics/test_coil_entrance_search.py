"""Ideal Coil entrance minimization uses the reference currents and optics."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import search_coil_spherical as search


class EntranceSearchTests(unittest.TestCase):
    def test_cumulative_terms_keep_sign_and_use_the_entrance_edge(self):
        sampled = np.array([[2., 1.], [-3., 2.], [5., -1.], [6., 2.], [7., -3.], [8., -20.]])
        c3, heights = search.entrance_metrics(sampled)
        np.testing.assert_array_equal(c3, [2., -3., 8.])
        np.testing.assert_allclose(heights, [.05, .1, .15])
        for bad in (0., np.inf, np.nan):
            sampled[-1, 1] = bad
            with self.assertRaisesRegex(ValueError, "entrance samples"):
                search.entrance_metrics(sampled)

    def test_reference_uses_one_continuous_fine_ray_for_all_cuts(self):
        first, last = search.BREAKS_MM[0], search.BREAKS_MM[-1]
        stations = (1896.9, 1985.9, 2246.9, 2449.4, 2586.9, last)
        field = 5.*np.pi/(last-first)

        def basis(state, z, *, include_fourth):
            self.assertTrue(include_fourth)
            self.assertLessEqual(np.diff(z).max(), .05+1.e-10)
            return (np.array([np.full_like(z, field), 0.*z, 0.*z]),
                    np.zeros((3, 1, len(z))), np.ones(1), [1])

        with patch.object(search, "basis", side_effect=basis):
            c3, c5 = search.entrance_reference(None, stations)
        np.testing.assert_allclose(c3, .5*(np.array(stations)[[0, 1, -1]]-first), rtol=1.e-10)
        self.assertGreater(c5, 0.)

    def test_per_lens_bounds_and_tighter_reference_c5_are_enforced(self):
        from tools.nanoprobe_total_field.diagnose_coil_waists import setup
        state = setup("nano_probe", projection="imaging")
        reference = (np.array([47., 48., 49.]), 16.5)
        bounds = []

        def unchanged(fun, x, **kwargs):
            self.assertTrue(np.isfinite(fun(x)))
            bounds.append(kwargs["bounds"])
            return SimpleNamespace(x=x.copy(), success=False, nit=0, message="kept the reference")

        ratios = (.3, .7)
        with patch.object(search, "minimize", side_effect=unchanged), \
                patch.object(search, "entrance_reference", return_value=reference):
            report = search.search(state, 4900., 1.3, 1600, 3000, entrance=True, diffraction_ratios=ratios)
            with self.assertRaisesRegex(ValueError, "reference C5"):
                search.search(state, 4900., entrance=True, c5_radial_max=-16.7)
        json.dumps(report, allow_nan=False)
        self.assertNotIn("regional", report)
        self.assertFalse(report["constraints_met"])
        self.assertEqual(report["c5_limit_mm"], 16.5)
        entrance = report["entrance"]
        self.assertEqual(entrance["stations_mm"]["IL_start"], 1985.9)
        self.assertAlmostEqual(sum(entrance["normalized_c3_weights"].values()), 1.)
        self.assertAlmostEqual(entrance["signed_c3_mm"]["specimen_to_camera"], report["estimated_c3_mm"])
        self.assertEqual(list(entrance["absolute_c3_limit_mm"].values()), reference[0].tolist())
        currents = report["candidate_section_currents_a"]
        peaks = [max(map(abs, currents[key])) for key in search.LENSES]
        limits = [1600., 3000., *np.minimum(3000., peaks[2:])]
        np.testing.assert_allclose(list(entrance["current_limit_a"].values()), limits)
        sizes = [len(currents[k]) for k in search.LENSES]
        for actual in bounds:
            upper = np.array([x[1] for x in actual[:sum(sizes)]])
            np.testing.assert_allclose(upper*180., np.repeat(limits, sizes))
        diffraction = report["diffraction"]
        self.assertTrue(np.all(np.array(diffraction["p1_p2_limit_a"]) <= np.array(peaks[-2:])*ratios+1.e-9))
        self.assertEqual(diffraction["reference_p1_p2_ratios"], list(ratios))
        for case, reference in [(report, entrance), (diffraction, diffraction)]:
            budget = np.asarray(reference["reference_p1_p2_peak_nt"])*entrance["leakage_limit_fraction"]
            self.assertTrue(np.all(np.asarray(case["p1_p2_limit_nt"]) <= budget))

    def test_reject_mixed_objectives_and_unexcited_diffraction_reference(self):
        with self.assertRaisesRegex(ValueError, "either"):
            search.search(None, 4900., regional=True, entrance=True)
        state = SimpleNamespace(sample=SimpleNamespace(z_mm=1599.2), camera=SimpleNamespace(z_mm=2986.65))
        with self.assertRaisesRegex(ValueError, "nonzero"):
            search.search(state, 4900., entrance=True, diffraction_ratios=[0., .8])
