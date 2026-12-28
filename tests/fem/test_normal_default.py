"""Guard the GUI and command-line Normal launch against source and current drift."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import normal_default as normal
from temsim.fem.profiles import default_c1_fem_profile, default_fem_profile, load_profile
from tools.nanoprobe_total_field import illumination, population_trace, replay, si110_image


def make_trace(folder, profile):
    """Small synthetic transport fixture using new, absolute tip quadrature weights."""
    from temsim.fem.illumination import read_lenses
    from temsim.fem.probe_screen import screen
    from temsim.fem.relay import reference
    from temsim.physics.fem_source_sampling import angular_budgets, landing_metrics

    folder.mkdir(parents=True, exist_ok=True)
    currents = normal.configured_currents(profile)
    plan = dict(schema="fem-illumination-v1", mode=normal.MODE, geometry="installed",
                reference=reference(profile), count=normal.COUNT, seed=normal.SEED, foil_diameter_um=100.,
                current_A=currents, lenses_A=read_lenses(currents), round_only=False,
                split=None, focus_calibration=None, field_sha256="synthetic-field")
    (folder / "proposal.json").write_text(json.dumps(plan), encoding="utf-8")
    ids = np.arange(0, normal.COUNT, 1000)
    weights, parents = normal.launch_records(profile)
    rng = np.random.default_rng(71)
    end = rng.normal(size=(len(ids), 4)) * [1e-10, 1e-10, .01, .01]
    probe = landing_metrics(end, weights[ids], parents[ids], project_focus=False)
    np.savez(folder / "landings.npz", ray_ids=ids, parent_ids=parents[ids], current_uA=weights[ids],
             end=end, energy_eV=np.full(len(ids), 300000.), entrance=end, entrance_z_m=.860,
             axial_field_T=0.)
    np.savez(folder / "paths.npz", z_mm=[450., 1550.], xy_mm=np.zeros((3, 2, 2)), source_ids=ids[:3],
             groups=[3, 3, 3], field_sha=plan["field_sha256"])
    report = dict(schema="temsim-population-trace-v1", illumination=plan, field_sha256=plan["field_sha256"],
                  emitted=normal.COUNT, gun_exit=200, C2_transmitted=len(ids), sample=len(ids),
                  source_sampling=dict(method="angular_quadrature", runs=[
                      dict(emitted=n, seed=normal.SEED+i) for i, n in enumerate(angular_budgets(normal.COUNT))]),
                  source_sha256=profile["source_phase_current_sha256"], solution_sha256=profile["solution_sha256"],
                  electrode_request_sha256=profile["electrode_request_sha256"],
                  emitted_nA=profile["source_current_uA"]*1000, sample_nA=probe["sample_pA"]/1000,
                  landings_sha256=hashlib.sha256((folder / "landings.npz").read_bytes()).hexdigest(),
                  geometric_probe=probe, gun_crossovers=dict(status="PASS"), gun_exit_z_mm=450., sample_z_mm=1550.,
                  relative_crossovers=dict(status="PASS", intervals=dict(test=dict(waist_z_mm=[550, 750, 950, 1150]))))
    report["geometric_screen"] = screen(report)
    (folder / "result.json").write_text(json.dumps(report), encoding="utf-8")
    return report


class NormalOperatingPointTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.manifest = default_fem_profile()
        cls.profile = load_profile(cls.manifest)

    def test_bare_and_explicit_profile_replays_use_the_gui_launch(self):
        args = illumination.parse_args(["new", *normal.options()])
        self.assertEqual(vars(args), vars(illumination.parse_args(["new"])))
        self.assertEqual((args.count, args.seed, args.aperture_um), (100000, 1249, 100.))
        with patch.object(illumination, "run") as run, patch.object(replay, "limit_worker"):
            for command in (["new"], ["new", "--profile", str(self.manifest)]):
                replay.main(command)
                self.assertTrue(run.call_args.kwargs["flat_output"])
                self.assertEqual(vars(run.call_args.args[0]), vars(args))
            replay.main(["new", "--count", "4096", "--seed", "93"])
            custom = run.call_args.args[0]
            self.assertEqual((custom.count, custom.seed, custom.relay), (4096, 93, normal.relay_path()))

    def test_other_instruments_and_explicit_other_settings_do_not_inherit_the_relay(self):
        for flags in (["--profile", str(default_c1_fem_profile())], ["--reference"], ["--coupled"],
                      ["--split"], ["--mode", "micro_probe"], ["--mode", "nano_probe_large_angle"],
                      ["--current", "OL=-11.3"]):
            with self.subTest(flags=flags):
                args = illumination.parse_args(["new", *flags])
                self.assertIsNone(args.relay)
                self.assertEqual(args.count, 4096)
        with self.assertRaisesRegex(ValueError, "sampling"):
            replay.replay(Path("unused"), legacy_reference=True, seed=22)

    def test_config_binds_to_the_validated_field_without_a_solution_pin(self):
        from temsim.fem.relay import reference, trial_currents
        self.assertEqual(normal.relay_path().parent.name, "physics")
        self.assertNotIn("reference", load_profile(normal.relay_path()))
        changed = self.profile | {"solution_sha256": "new-solution"}
        trial = normal.load_relay(changed, normal.relay_path())
        self.assertEqual(trial["reference"], reference(changed))
        self.assertEqual(len(trial_currents(changed, trial)), 16)
        with self.assertRaisesRegex(ValueError, "different working point"):
            trial_currents(self.profile, trial)
        with self.assertRaisesRegex(ValueError, "fixed inputs"):
            normal.configured_currents(self.profile | {"c2_aperture_um": 50.})

    def test_current_run_uses_absolute_angular_weights(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        expected = make_trace(folder, self.profile)
        report = normal.verify(folder, self.profile)
        self.assertEqual(report, expected)
        self.assertEqual(report["source_sampling"]["runs"], [
            dict(emitted=size, seed=1249+i) for i, size in enumerate((65536, 32768, 1024, 512, 128, 32))
        ])
        criteria = report["geometric_screen"]["criteria"]
        self.assertEqual(criteria["emitted"]["status"], "PASS")
        self.assertEqual(criteria["d95_nm"]["maximum"], .136)
        self.assertEqual(criteria["rms_radius_nm"]["maximum"], .068)
        with np.load(folder / "landings.npz") as arrivals:
            self.assertGreater(np.ptp(arrivals["current_uA"]), 0)
            self.assertAlmostEqual(arrivals["current_uA"].sum() * 1e6, report["geometric_probe"]["sample_pA"])

    def test_replay_rejects_wrong_seed_count_based_current_or_swapped_weights(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp) / "run"
            make_trace(folder, self.profile)
            path = folder / "result.json"
            report = normal.verify(folder, self.profile)
            for change in (dict(source_sampling={"method": "angular_quadrature",
                                                "runs": [dict(emitted=100000, seed=1249)]}),
                           dict(geometric_screen={"status": "PASS"}),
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
            with self.assertRaisesRegex(ValueError, "geometric measurement|current_uA"):
                normal.verify(folder, self.profile)

    def test_statistics_and_haadf_accept_the_same_normal_population(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        result = make_trace(tmp / "population", self.profile)
        with (patch.object(population_trace, "limit_worker"),
              patch.object(illumination, "run_normal", return_value=result.copy()) as run):
            output = Path(tmp) / "stats.json"
            population_trace.main([str(output)])
            self.assertEqual(run.call_args.kwargs, dict(count=100000, seed=1249, gun_cache=None))
            self.assertEqual(load_profile(output)["illumination"], result["illumination"])
            with (patch.object(si110_image, "limit_worker"),
                  patch.object(si110_image, "validate_active_fem_profile"),
                  patch.object(si110_image, "trial_trace", side_effect=RuntimeError("stop at sample")) as trace):
                with self.assertRaisesRegex(RuntimeError, "stop at sample"):
                    si110_image.main([str(Path(tmp) / "scan")])
                destination = tmp / "scan" / "illumination"
                run.assert_called_with(destination, self.manifest, count=100000, seed=1249, gun_cache=None)
                trace.assert_called_once_with(destination, self.profile)

    def test_scan_rejects_weight_changes_even_when_current_is_preserved(self):
        illumination = Path(self.enterContext(TemporaryDirectory()))
        report = make_trace(illumination, self.profile)
        meta = dict(field_sha256=report["field_sha256"], source_sampling=report["source_sampling"],
                    arrivals=report["sample"], emitted=report["emitted"], sample_pA=report["sample_nA"]*1000,
                    landings_sha256=report["landings_sha256"])
        normal.check_scan_source(illumination, illumination, meta)
        with TemporaryDirectory() as folder, np.load(illumination / "landings.npz") as source:
            scan = Path(folder)
            path = scan / "landings.npz"
            rays = dict(source)
            rays["current_uA"] = np.roll(rays["current_uA"], 1)
            np.savez_compressed(path, **rays)
            meta["landings_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            with self.assertRaisesRegex(ValueError, "current_uA"):
                normal.check_scan_source(illumination, scan, meta)
