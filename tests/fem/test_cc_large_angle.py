"""Low-Cc replay, merit gradients, wave halo metrics and axial-step controls."""
import contextlib
import hashlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.large_angle_wave import halo_metrics
from temsim.fem.profiles import load_profile
from temsim.paths import bundled_root
from tools.nanoprobe_total_field import illumination
from tools.nanoprobe_total_field.cc_convergence import subdivide
from tools.nanoprobe_total_field.cc_sampling import half_indices
from tools.nanoprobe_total_field.higher_order_fit import _loss


DATA = bundled_root() / "docs/nanoprobe/data/large_angle_cc"


class CcLargeAngleTests(unittest.TestCase):
    def test_sampling_preserves_bands_and_antipodal_pairs(self):
        n = 131072
        halves = half_indices(np.arange(n), n)
        np.testing.assert_array_equal(halves[::2], halves[1::2])
        for band, size in zip(np.split(halves, [n//2, 3*n//4, 7*n//8]), (n//2, n//4, n//8, n//8)):
            np.testing.assert_array_equal(np.bincount(band), [size//2, size//2])
        with self.assertRaises(ValueError):
            half_indices(np.array([n]), n)

    def test_fixed_replay_archives_and_wave_current(self):
        old, new = [load_profile(DATA / name / "result.json") for name in ("previous", "validation")]
        convergence = load_profile(DATA / "cc_convergence.json")
        pairs = load_profile(DATA / "pairs.json")["trials"][0]
        self.assertTrue(pairs["passed"])
        self.assertEqual(pairs["field_sha256"], new["field_sha256"])
        self.assertEqual((pairs["pairs"], pairs["arrived_pairs"], pairs["unmatched_pairs"]), (96, 84, 0))
        for name, key, run in (("previous", "before", old), ("validation", "after", new)):
            path = DATA / name
            self.assertEqual(run["emitted"], 131072)
            self.assertEqual(run["illumination"], load_profile(path / "proposal.json"))
            self.assertEqual(run["field_sha256"], convergence[key]["field_sha256"])
            self.assertLess(abs(convergence[key]["step_change_mm"]), 1.e-6)
            self.assertEqual(run["fixed_exit_cc"]["cc_mm"], convergence[key]["original"]["cc_mm"])
            self.assertEqual(run["large_angle_crossovers"]["status"], "PASS")
            self.assertEqual(run["fixed_current_validation"]["column_waists"], 5)
            for result in ("geometric_probe", "wave_probe"):
                self.assertLess(abs(run[result]["alpha95_mrad"]-35.), 1.)
            for filename, digest in (("landings", "landings"), ("paths", "paths"), ("wave_probe", "wave")):
                raw = (path / (filename+".npz")).read_bytes()
                self.assertEqual(hashlib.sha256(raw).hexdigest(), run[digest+"_sha256"])
            with np.load(path / "wave_probe.npz") as wave:
                self.assertEqual(str(wave["landings_sha256"]), run["landings_sha256"])
                self.assertAlmostEqual(wave["intensity_uA"].sum()*1.e6, run["geometric_probe"]["sample_pA"])
        self.assertEqual(hashlib.sha256((DATA / "proposal.json").read_bytes()).hexdigest(),
                         new["fixed_current_validation"]["proposal_sha256"])
        self.assertLess(new["fixed_exit_cc"]["cc_mm"], old["fixed_exit_cc"]["cc_mm"])
        for key in ("d50_nm", "d95_nm", "outside_05_fraction", "outside_05_peak_ratio", "third_harmonic_fraction"):
            self.assertLess(new["wave_probe"][key], old["wave_probe"][key])

    def test_fixed_optics_and_independent_larger_population(self):
        args = ["--mode", "nano_probe_large_angle", "--cc-large-angle"]
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(sys, "argv", ["illumination", str(Path(tmp)/"new"), *args]),
              patch.object(illumination, "limit_worker"),
              patch("tools.nanoprobe_total_field.large_angle_aperture.validate") as validate):
            illumination.main()
            self.assertEqual(validate.call_args.kwargs["count"], 131072)
            self.assertEqual(validate.call_args.kwargs["seed"], 43153)
            self.assertEqual(validate.call_args.kwargs["diameter"], 200.)
            plan = load_profile(validate.call_args.args[0])
            checkpoint = load_profile(DATA / "checkpoint.json")
            self.assertEqual(plan["foil_diameter_um"], 2.85)
            self.assertEqual(plan["foil_diameter_um"], checkpoint["diameter_um"])
            self.assertEqual(checkpoint["seed"], plan["cc_correction"]["training_seed"])
            self.assertNotEqual(checkpoint["seed"], validate.call_args.kwargs["seed"])
            self.assertEqual(plan["geometry"], "installed")
            self.assertEqual(plan["lenses_A"]["C1"], checkpoint["C1_A"])
            self.assertEqual(plan["lenses_A"]["C2"], checkpoint["C2_A"])
            for k, v in plan["current_A"].items():
                if k.startswith("objective_lens/"):
                    self.assertEqual(v, plan["lenses_A"]["OL"])
        for extra in (["--higher-order-large-angle"], ["--threefold-large-angle"], ["--coupled"],
                      ["--current", "OL=-12"], ["--focus-lens", "OL"], ["--aperture-um", "4"]):
            with (patch.object(sys, "argv", ["illumination", "unused", *args, *extra]),
                  contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                illumination.main()

    def test_halo_and_median_cost_derivatives(self):
        rng = np.random.default_rng(9017)
        xy = rng.normal(size=(400, 2))*.15
        changes = rng.normal(size=(400, 2, 5))
        w = rng.uniform(.1, 1., len(xy))
        w /= w.sum()
        da = rng.normal(size=5)
        def fit(t):
            return _loss(xy, changes, w, 35.13, da, .027, t, target=35.08,
                         median_weight=2.2, halo_weight=.45)
        t = np.linspace(-.015, .008, 5)
        h = 1.e-6
        numeric = [(fit(t+d)[0]-fit(t-d)[0])/(2.*h) for d in h*np.eye(5)]
        np.testing.assert_allclose(fit(t)[1], numeric, rtol=1.e-6, atol=1.e-7)

    def test_halo_uses_diameter_and_keeps_ring_orientation(self):
        axis = np.arange(-8, 9)*.1
        img = np.zeros((17, 17))
        img[8, 8], img[8, 10], img[8, 5], img[8, 14] = 10., 5., 3., 2.
        m = halo_metrics(axis, img, [0., 0.])
        self.assertAlmostEqual(m["outside_05_fraction"], .25)
        self.assertAlmostEqual(m["outside_10_fraction"], .1)
        self.assertAlmostEqual(m["outside_05_peak_ratio"], .3)
        self.assertAlmostEqual(m["third_harmonic_fraction"], .5)
        mirror = halo_metrics(axis, img+img[::-1, ::-1], [0., 0.])
        self.assertAlmostEqual(mirror["third_harmonic_fraction"], 0.)
        for k, v in halo_metrics(axis, 17*img, [0., 0.]).items():
            self.assertAlmostEqual(v, m[k])

    def test_half_step_preserves_stop_faces_and_electric_knots(self):
        z = np.array([.45, .5001, .56, .67])
        radius = np.array([1.e-3, 1.425e-6, 2.e-3])
        electric = np.linspace(.42, .73, 31)
        mesh = dict(z=z, radius=radius, observations=np.array([0, 2, 3]))
        fine = subdivide(mesh, electric)
        np.testing.assert_array_equal(fine["z"][::2], z)
        np.testing.assert_array_equal(fine["radius"], np.repeat(radius, 2))
        np.testing.assert_array_equal(fine["z"][fine["observations"]], z[mesh["observations"]])
        nodes = electric[fine["electric_index"]] + fine["electric_fraction"]*fine["electric_dz"]
        np.testing.assert_allclose(nodes[::2], fine["z"])
        np.testing.assert_allclose(nodes[1::2], .5*(fine["z"][:-1]+fine["z"][1:]))
