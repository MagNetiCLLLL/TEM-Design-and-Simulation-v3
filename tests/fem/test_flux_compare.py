"""Matched currents, full arrival sets and the fixed-exit Cc replay pair."""
from pathlib import Path
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import cc_convergence, threefold_report


class FluxComparisonTests(unittest.TestCase):
    def balance(self, old, new, *, c2=2.85, alpha=35.):
        records = [dict(current_uA=np.array(u, dtype=float)*1.e-6) for u in (old, new)]
        reports = [dict(c2_um=diameter, wave=dict(sample_pA=sum(u), alpha95_mrad=angle))
                   for u, diameter, angle in [(old, 2.85, 35.), (new, c2, alpha)]]
        return threefold_report._flux_balance(reports, records, np.array([0]), np.array([0]))

    def test_compare_current_after_matching_launches(self):
        b = self.balance([150., 100.], [150., 40., 70.], c2=2.9)
        self.assertAlmostEqual(b["shared_pA"], 150.)
        self.assertAlmostEqual(b["lost_pA"], 100.)
        self.assertAlmostEqual(b["gained_pA"], 110.)
        self.assertAlmostEqual(b["delta_pA"], 10.)
        self.assertAlmostEqual(b["change_fraction"], .04)
        self.assertAlmostEqual(b["exposure_factor"], 250./260.)
        self.assertFalse(b["identical_arrivals"])
        with self.assertRaisesRegex(ValueError, "decreased"):
            self.balance([150., 100.], [150., 45., 54.])
        # A small absolute loss can disappear from a subtraction of rounded totals.
        with self.assertRaisesRegex(ValueError, "decreased"):
            self.balance([250., 1.e-15], [250.])
        with self.assertRaisesRegex(ValueError, "C2"):
            self.balance([250.], [250.], c2=2.84999)
        with self.assertRaisesRegex(ValueError, "semiangle"):
            self.balance([250.], [250.], alpha=36.1)

    def test_identical_launches_reuse_each_wave_with_original_weights(self):
        source = dict(count=262144, seed=69847, c1_diameter_um=200., specimen_mm=1599.2, gun_exit=229000,
                      launches_sha256="emission", stops_sha256="stops", reference={}, source_sampling={})
        fit = dict(training_seed=8107, baseline_field_sha256="A", preserve_current=True)
        rays = dict(ray_ids=np.array([2, 4]), parent_ids=np.array([0, 1]), energy_eV=np.array([3.e5, 3.e5+.1]),
                    current_uA=np.array([1.e-4, 1.5e-4]))
        traces, summaries = [], []
        for field, cc, d50 in [("A", 2.25, .19), ("B", 2.24, .18)]:
            trace = dict(field_sha256=field, fixed_exit_cc=dict(field_sha256=field, cc_mm=cc),
                         wave_probe=dict(centroid_xy_nm=[0., 0.]), illumination=dict(cc_correction=fit))
            traces.append((trace, rays if field == "A" else {k: v[::-1] for k, v in rays.items()}))
            wave = dict(sample_pA=250., alpha95_mrad=35., d50_nm=d50, d95_nm=.6, phase_residual_rms_nm=.001,
                        warnings=[], third_harmonic_fraction=.1, outside_05_fraction=.08,
                        outside_10_fraction=.02, outside_05_peak_ratio=.02)
            summaries.append(dict(field_sha256=field, c2_um=2.85, wave=wave, geometric={}, aberrations={}))
        with (patch.object(threefold_report, "load_profile", return_value={}),
              patch.object(threefold_report, "_read", return_value=(source, None, None, None)),
              patch.object(threefold_report, "trial_trace", side_effect=traces),
              patch.object(threefold_report, "trial_fields"),
              patch.object(threefold_report, "_image", return_value=(np.arange(3), np.eye(3))),
              patch.object(threefold_report, "_summarize", side_effect=summaries),
              patch.object(threefold_report, "reconstruct") as reconstruct):
            report, _ = threefold_report.compare("before", "after")
            reconstruct.assert_not_called()
        self.assertEqual(report["schema"], "large-angle-flux-wave-check-v1")
        self.assertTrue(report["flux"]["identical_arrivals"])
        self.assertEqual(report["flux"]["delta_pA"], 0.)
        self.assertEqual(report["flux"]["exposure_factor"], 1.)
        self.assertEqual(report["before"]["common_wave"]["d50_nm"], .19)
        self.assertEqual(report["after"]["common_wave"]["d50_nm"], .18)
        self.assertEqual(report["after"]["cc_mm"], 2.24)

    def test_convergence_routes_plans_and_sample(self):
        old = dict(field_sha256="baseline", c1_diameter_um=200., foil_diameter_um=2.85)
        new = dict(old, cc_correction=dict(baseline_field_sha256="baseline", preserve_current=True))
        for flux, names, budget in [(True, ["large_angle_cc", "large_angle_flux"], (262144, 69847)),
                                    (False, ["large_angle_threefold", "large_angle_cc"], (131072, 43153))]:
            with (patch.object(cc_convergence, "load_profile", side_effect=[{}, old, new]) as load,
                  patch.object(cc_convergence, "incident", side_effect=StopIteration) as incident,
                  self.assertRaises(StopIteration)):
                cc_convergence.measure(Path("cache"), flux=flux)
            self.assertEqual([c.args[0].parent.name for c in load.call_args_list[1:]], names)
            self.assertEqual(incident.call_args.args[2:4], budget)
        with (patch.object(cc_convergence, "load_profile", side_effect=[{}, old, dict(new, foil_diameter_um=2.8)]),
              self.assertRaisesRegex(ValueError, "C2")):
            cc_convergence.measure(Path("cache"), flux=True)
