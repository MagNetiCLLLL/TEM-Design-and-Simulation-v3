"""Large Angle harmonics, source perturbation, CLI and archived wave diagnostics."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.profiles import load_profile
from temsim.fem.threefold import ThreefoldMerit
from temsim.paths import bundled_root
from temsim.physics.fei_tip_transport import REST_EV
from tools.nanoprobe_total_field import illumination
from tools.nanoprobe_total_field.threefold_emission import perturb


DATA = bundled_root() / "docs/nanoprobe/data/large_angle_threefold"


class ThreefoldTests(unittest.TestCase):
    def test_separate_harmonics_energy_and_merit_derivative(self):
        rng = np.random.default_rng(871)
        v = np.sqrt(rng.random(700))*np.exp(2j*np.pi*rng.random(700))
        v = np.r_[v, -v]/np.max(abs(v))
        energy = 3.e5+rng.normal(size=len(v))
        pupil = np.column_stack((v.real, v.imag))
        source = np.column_stack((pupil*.04, pupil))*1.e-4
        merit = ThreefoldMerit(source, energy, np.ones(len(v)))
        z = (.24*np.conj(v)**2 + .19j*v**4 + .6*v*abs(v)**2 + .33*(energy-energy.mean())*v)
        xy = np.column_stack((z.real, z.imag))
        m = merit.measure(xy*1.e-9)
        self.assertAlmostEqual(m["threefold_rms_nm"], np.sqrt(.24**2/3+.19**2/5), places=9)
        self.assertAlmostEqual(m["effective_sensitivity_nm_per_eV"], .33*np.sqrt(np.mean(abs(v)**2)), places=9)
        response = rng.normal(size=(len(v), 2, 3))
        residual, jac = merit(xy, response)
        for i in range(3):
            moved, _ = merit(xy+.01*response[:, :, i], response)
            np.testing.assert_allclose(residual+.01*jac[:, i], moved, atol=1.e-10)
        with self.assertRaisesRegex(ValueError, "spread"):
            ThreefoldMerit(source, np.ones(len(v)), np.ones(len(v)))

    def test_emission_perturbation_preserves_local_transverse_momentum(self):
        normal = np.array([.6, 0., .8])
        tangent = np.array([-.8, 0., .6])
        phase = np.array([np.r_[(normal-[0., 0., 1.])*1.e-7, normal*a+.00032*tangent]
                          for a in [.0011, .000001]])
        offsets = np.array([-.04, -.02, .02, .04])
        launches, keep = perturb(phase, offsets, 1.e-7)
        np.testing.assert_array_equal(keep, [True, False])
        np.testing.assert_allclose(launches[:, 3:] @ tangent, .00032, atol=1.e-15)
        gamma = np.sqrt(1.+np.sum(launches[:, 3:]**2, axis=1))
        expected = np.sqrt(1.+phase[0, 3:] @ phase[0, 3:])
        np.testing.assert_allclose((gamma-expected)*REST_EV, offsets, atol=2.e-10)

    def test_select_fixed_plan(self):
        args = ["--mode", "nano_probe_large_angle", "--threefold-large-angle"]
        with (tempfile.TemporaryDirectory() as tmp,
              patch.object(sys, "argv", ["illumination", str(Path(tmp)/"trial"), *args]),
              patch.object(illumination, "limit_worker"),
              patch("tools.nanoprobe_total_field.large_angle_aperture.validate") as run):
            illumination.main()
            self.assertEqual(run.call_args.kwargs["count"], 65536)
            self.assertEqual(run.call_args.kwargs["seed"], 19271)
            self.assertEqual(run.call_args.kwargs["diameter"], 200.)
            plan = load_profile(run.call_args.args[0])
            self.assertIn("threefold_correction", plan)
            self.assertEqual(plan["foil_diameter_um"], 4.)
        for option in (["--higher-order-large-angle"], ["--focus-lens", "OL"], ["--aperture-um", "13"]):
            with (patch.object(sys, "argv", ["illumination", "unused", *args, *option]),
                  contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit)):
                illumination.main()

    def test_replay_archive(self):
        from tools.nanoprobe_total_field.threefold_report import _image
        trace = load_profile(DATA / "validation/result.json")
        x, intensity = _image(DATA / "validation", trace)
        self.assertEqual(len(x), 1024)
        self.assertEqual(trace["emitted"], 65536)
        self.assertEqual(trace["fixed_current_validation"]["column_waists"], 5)
        self.assertEqual(trace["large_angle_crossovers"]["status"], "PASS")
        self.assertAlmostEqual(trace["geometric_probe"]["alpha95_mrad"], 35., delta=1.)
        wave = trace["wave_probe"]
        self.assertAlmostEqual(wave["alpha95_mrad"], 35., delta=1.)
        self.assertAlmostEqual(wave["sample_pA"], intensity.sum()*1.e6, places=7)
        self.assertLess(wave["d50_nm"], .26)
        self.assertLess(wave["d95_nm"], .86)
        self.assertLess(trace["threefold_diagnostics"]["threefold_rms_nm"], .06)
        self.assertTrue(any("lobes" in warning for warning in wave["warnings"]))
        self.assertEqual(trace["field_sha256"], load_profile(DATA / "proposal.json")["field_sha256"])
        pairs = load_profile(DATA / "pairs.json")
        self.assertTrue(pairs["passed"])
        self.assertEqual(pairs["trials"][0]["arrived_pairs"], 96)
        self.assertEqual(pairs["trials"][0]["field_sha256"], trace["field_sha256"])
        with self.assertRaisesRegex(ValueError, "changed"):
            _image(DATA / "validation", dict(trace, wave_sha256="changed"))

    def test_matched_comparison_and_energy_checks(self):
        report = load_profile(DATA / "analysis/comparison.json")
        old, new = report["before"], report["after"]
        self.assertEqual(report["source"]["count"], 65536)
        self.assertNotEqual(report["source"]["seed"], load_profile(DATA / "proposal.json")["seed"])
        self.assertEqual(report["common_arrivals"], 48512)
        self.assertEqual(len(new["waists_mm"]), 5)
        self.assertEqual((old["c2_um"], new["c2_um"]), (13., 4.))
        self.assertGreater(new["wave"]["sample_pA"], old["wave"]["sample_pA"])
        self.assertAlmostEqual(old["common_wave"]["sample_pA"], new["common_wave"]["sample_pA"])
        for population in ("", "common_"):
            for key in ("d50_nm", "d95_nm"):
                self.assertLess(new[population+"wave"][key], old[population+"wave"][key])
            for key in ("threefold_rms_nm", "energy_rms_nm", "effective_sensitivity_nm_per_eV"):
                self.assertLess(new[population+"aberrations"][key], old[population+"aberrations"][key])
        self.assertLess(new["wave"]["third_harmonic_fraction"], old["wave"]["third_harmonic_fraction"])
        for name in ("chromatic", "emission", "emission_fine"):
            check = load_profile(DATA / (name+".json"))
            self.assertEqual((check["old_field"], check["new_field"]),
                             (old["field_sha256"], new["field_sha256"]))
            self.assertGreater(check["common_strata"], .9*check["strata"])
            for key in ("rms_nm_per_eV", "coarse_nm_per_eV"):
                if name == "chromatic":
                    # At fixed gun exit the derivative actually got worse.
                    self.assertGreater(check["after"][key], check["before"][key])
                else:
                    self.assertLess(check["after"][key], check["before"][key])
        for row in load_profile(DATA / "analysis/sensitivity.json"):
            self.assertAlmostEqual(row["d50_nm"], new["wave"]["d50_nm"], delta=.01)
            self.assertAlmostEqual(row["d95_nm"], new["wave"]["d95_nm"], delta=.03)
            self.assertAlmostEqual(row["sample_pA"], new["wave"]["sample_pA"], places=7)
