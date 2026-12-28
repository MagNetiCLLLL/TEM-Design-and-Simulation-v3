"""Higher-order Large Angle calibration, optimizer and replay contracts."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.profiles import load_profile
from temsim.paths import bundled_root
from tools.nanoprobe_total_field import illumination
from tools.nanoprobe_total_field.higher_order_fit import _loss, _sensitivity_basis
from tools.nanoprobe_total_field.large_angle_aperture import _budgets, _pool_current
from tools.nanoprobe_total_field.large_angle_report import compare


DATA = bundled_root() / "docs/nanoprobe/data/large_angle_higher_order"
PREVIOUS = DATA.parent / "large_angle_corrected/holdout_c1"


class HigherOrderTests(unittest.TestCase):
    def test_exact_gui_budget_preserves_total_emission(self):
        for count in (16384, 32768, 65536, 100000):
            budgets = _budgets(count)
            w = np.concatenate([np.full(n, 15./n) for n in budgets])
            _pool_current(w, budgets, 15.)
            self.assertEqual(len(w), count)
            np.testing.assert_allclose(w, 15./count)
            self.assertAlmostEqual(w.sum(), 15.)

    def test_soft_quantile_gradient(self):
        rng = np.random.default_rng(1234)
        pos = rng.normal(size=(240, 2))*.2
        response = rng.normal(size=(240, 2, 5))
        w = rng.uniform(.2, 1., len(pos))
        w /= w.sum()
        da = rng.normal(size=5)
        t = np.full(5, .01)

        def objective(x):
            return _loss(pos, response, w, 35.1, da, .027, x)

        h = 1.e-6
        derivative = [(objective(t+v)[0]-objective(t-v)[0])/(2*h) for v in h*np.eye(5)]
        np.testing.assert_allclose(objective(t)[1], derivative, atol=1.e-7, rtol=1.e-6)

    def test_broken_launch_pairs_are_rejected(self):
        w = np.ones(400)
        w[1] *= 2.
        with self.assertRaisesRegex(ValueError, "pairs"):
            _sensitivity_basis(np.zeros((len(w), 4)), np.ones(len(w)), w)

    def test_dispatch_and_population_defaults(self):
        mode = ["--mode", "nano_probe_large_angle"]
        cases = [
            (["--higher-order-large-angle"], 65536, 19271),
            (["--higher-order-large-angle", "--seed", "8107", "--count", "16384"], 16384, 8107),
            (["--fixed-large-angle"], 4096, 1249),
        ]
        for flags, count, seed in cases:
            with (self.subTest(flags=flags), tempfile.TemporaryDirectory() as tmp,
                  patch.object(sys, "argv", ["illumination", str(Path(tmp)/"trial"), *mode, *flags]),
                  patch.object(illumination, "limit_worker"),
                  patch("tools.nanoprobe_total_field.large_angle_aperture.validate") as run):
                illumination.main()
                self.assertEqual(run.call_args.kwargs["count"], count)
                self.assertEqual(run.call_args.kwargs["seed"], seed)
                self.assertEqual(run.call_args.kwargs["diameter"], 200.)
                plan = load_profile(run.call_args.args[0])
                self.assertEqual("higher_order_correction" in plan, flags[0] == "--higher-order-large-angle")

    def test_fixed_replay_rejects_mixed_controls(self):
        args = ["illumination", "unused", "--mode", "nano_probe_large_angle", "--higher-order-large-angle"]
        for extra in (["--fixed-large-angle"], ["--coupled"], ["--focus-lens", "OL"], ["--aperture-um", "10"]):
            with (self.subTest(extra=extra), patch.object(sys, "argv", args+extra),
                  contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                illumination.main()

    def test_full_training_population(self):
        report, _ = compare(PREVIOUS, DATA / "training", tolerance=.5)
        after = report["after"]["geometric_probe"]
        self.assertEqual(after["sample"], 12112)
        self.assertLess(after["d95_nm"], .95)
        self.assertLess(after["rms_radius_nm"], .29)
        self.assertEqual(len(report["after"]["waists_mm"]), 5)
        self.assertEqual(report["source"]["c1_diameter_um"], 200.)
        for side in ("before", "after"):
            plan = load_profile((PREVIOUS if side == "before" else DATA) / "proposal.json")
            self.assertEqual(plan["field_sha256"], report[side]["field_sha256"])
        for key in ("condenser_lens_1/physical-pack-0", "condenser_lens_2/physical-pack-1"):
            self.assertEqual(report["before"]["current_A"][key], report["after"]["current_A"][key])

    def test_independent_matched_large_population(self):
        report, _ = compare(DATA / "previous", DATA / "validation")
        plan = load_profile(DATA / "proposal.json")
        self.assertEqual(report["source"]["count"], 65536)
        self.assertNotEqual(plan["seed"], report["source"]["seed"])
        self.assertTrue(report["source"]["launches_sha256"])
        self.assertEqual(report["after"]["field_sha256"], plan["field_sha256"])
        self.assertEqual(report["before"]["field_sha256"],
                         plan["higher_order_correction"]["baseline_field_sha256"])
        before, after = report["before"], report["after"]
        self.assertEqual(len(after["waists_mm"]), 5)
        self.assertEqual(after["geometric_probe"]["sample"], 48516)
        self.assertAlmostEqual(after["geometric_probe"]["alpha95_mrad"], 35., delta=1.)
        self.assertLess(after["geometric_probe"]["d95_nm"], 1.)
        for key in ("d50_nm", "d95_nm", "d99_nm", "rms_radius_nm"):
            self.assertLess(after["geometric_probe"][key], before["geometric_probe"][key])
        for key in ("C43", "C50", "C56"):
            self.assertLess(abs(after["phase_fit"]["terms"][key]["value_nm"]),
                            abs(before["phase_fit"]["terms"][key]["value_nm"]))
        pairs = load_profile(DATA / "pairs.json")
        self.assertTrue(pairs["passed"])
        self.assertEqual(pairs["trials"][0]["arrived_pairs"], 96)
        self.assertEqual(pairs["trials"][0]["field_sha256"], after["field_sha256"])
