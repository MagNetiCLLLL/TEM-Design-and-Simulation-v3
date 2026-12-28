"""Guard the GUI and command-line Normal launch against source and current drift."""
import hashlib
import json
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import normal_default as normal
from temsim.fem.profiles import default_c1_fem_profile, default_fem_profile, load_profile
from tools.nanoprobe_total_field import illumination, population_trace, replay, si110_image


class NormalOperatingPointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = default_fem_profile()
        cls.profile = load_profile(cls.manifest)

    def test_bare_and_explicit_profile_replays_use_the_gui_launch(self):
        args = illumination.parse_args(["new", *normal.options()])
        self.assertEqual(vars(args), vars(illumination.parse_args(["new"])))
        self.assertEqual((args.count, args.seed, args.aperture_um), (4096, 1249, 100.))
        with patch.object(illumination, "run") as run, patch.object(replay, "limit_worker"):
            for command in (["new"], ["new", "--profile", str(self.manifest)]):
                replay.main(command)
                self.assertTrue(run.call_args.kwargs["flat_output"])
                self.assertEqual(vars(run.call_args.args[0]), vars(args))
            replay.main(["new", "--count", "100000", "--seed", "93"])
            custom = run.call_args.args[0]
            self.assertEqual((custom.count, custom.seed, custom.relay), (100000, 93, normal.relay_path()))

    def test_other_instruments_and_explicit_other_settings_do_not_inherit_the_relay(self):
        for flags in (["--profile", str(default_c1_fem_profile())], ["--reference"], ["--coupled"],
                      ["--split"], ["--mode", "micro_probe"], ["--mode", "nano_probe_large_angle"],
                      ["--current", "OL=-11.3"]):
            with self.subTest(flags=flags):
                self.assertIsNone(illumination.parse_args(["new", *flags]).relay)
        with self.assertRaisesRegex(ValueError, "sampling"):
            replay.replay(Path("unused"), legacy_reference=True, seed=22)

    def test_preview_uses_absolute_angular_weights(self):
        report = normal.verify(normal.preview_dir(), self.profile)
        self.assertEqual([report[k] for k in ("emitted", "gun_exit", "C2_transmitted", "sample")],
                         [4096, 3596, 1422, 1422])
        self.assertAlmostEqual(report["sample_nA"] * 1000, 143.634866530, places=8)
        self.assertAlmostEqual(report["geometric_probe"]["alpha95_mrad"], 29.66531678, places=7)
        with np.load(normal.preview_dir() / "landings.npz") as arrivals:
            self.assertGreater(np.ptp(arrivals["current_uA"]), 0)
            self.assertAlmostEqual(arrivals["current_uA"].sum() * 1e6, report["geometric_probe"]["sample_pA"])

    def test_replay_rejects_wrong_seed_count_based_current_or_swapped_weights(self):
        with TemporaryDirectory() as tmp:
            folder = copytree(normal.preview_dir(), Path(tmp) / "run")
            path = folder / "result.json"
            report = normal.verify(folder, self.profile)
            for change in (dict(source_sampling={"method": "angular_quadrature",
                                                "runs": [dict(emitted=4096, seed=123)]}),
                           dict(sample_nA=report["emitted_nA"] * report["sample"] / report["emitted"])):
                path.write_text(json.dumps(report | change), encoding="utf-8")
                with self.assertRaises(ValueError):
                    normal.verify(folder, self.profile)
            archive = folder / "landings.npz"
            with np.load(archive) as data:
                rays = dict(data)
            rays["current_uA"] = np.roll(rays["current_uA"], 1)
            np.savez_compressed(archive, **rays)
            report["landings_sha256"] = hashlib.sha256(archive.read_bytes()).hexdigest()
            path.write_text(json.dumps(report), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "current_uA"):
                normal.verify(folder, self.profile)

    def test_statistics_and_haadf_accept_the_same_normal_population(self):
        with (TemporaryDirectory() as tmp, patch.object(population_trace, "limit_worker"),
              patch.object(illumination, "run_normal", return_value=load_profile(
                  normal.preview_dir() / "result.json")) as run):
            output = Path(tmp) / "stats.json"
            population_trace.main([str(output)])
            self.assertEqual(run.call_args.kwargs, dict(count=4096, seed=1249, gun_cache=None))
            self.assertEqual(load_profile(output)["illumination"], load_profile(normal.preview_dir() / "proposal.json"))
            with (patch.object(si110_image, "limit_worker"),
                  patch.object(si110_image, "validate_active_fem_profile"),
                  patch.object(si110_image, "trial_trace", side_effect=RuntimeError("stop at sample")) as trace):
                with self.assertRaisesRegex(RuntimeError, "stop at sample"):
                    si110_image.main([str(Path(tmp) / "scan")])
                trace.assert_called_once_with(normal.preview_dir(), self.profile)
