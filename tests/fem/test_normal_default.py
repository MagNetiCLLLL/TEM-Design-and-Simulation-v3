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


def make_trace(folder, profile, *, dual_gap=False):
    """Small synthetic transport fixture using new, absolute tip quadrature weights."""
    from temsim.fem.illumination import read_lenses
    from temsim.fem.probe_screen import screen
    from temsim.fem.relay import reference
    from temsim.physics.fem_source_sampling import angular_budgets, landing_metrics

    folder.mkdir(parents=True, exist_ok=True)
    currents = normal.dual_gap_drives(profile) if dual_gap else normal.configured_currents(profile)
    plan = dict(schema="fem-illumination-v1", mode=normal.MODE,
                geometry=normal.DUAL_GAP if dual_gap else "installed",
                reference=reference(profile), count=normal.COUNT, seed=normal.SEED, foil_diameter_um=100.,
                current_A=currents, lenses_A=read_lenses(currents), round_only=False,
                split=None, focus_calibration=None, field_sha256="synthetic-field")
    if dual_gap:
        plan["split"] = dict(schema="split-condenser-v2", return_plate=True, pitch_mm=.5,
                             basis_sha256=["a"*64, "b"*64], section_local_zr_mm={"midplate": []})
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

    def test_parallel_tem_b_has_its_own_relay_and_requires_the_same_objective(self):
        from temsim.fem.illumination import LENSES, read_lenses, set_lenses
        args = illumination.parse_args(["new", "--mode", "micro_probe", "--tem-b"])
        self.assertEqual((args.count, args.seed, args.aperture_um), (100000, 1249, 100.))
        self.assertTrue(args.split)
        self.assertFalse(args.split_return or args.relay)
        with TemporaryDirectory() as folder:
            report = make_trace(Path(folder), self.profile, dual_gap=True)
        plan = report["illumination"]
        self.assertFalse(normal.matches_tem_b(report, self.profile))
        currents = {k: v if k.partition("/")[0] in LENSES.values() else 0.
                    for k, v in plan["current_A"].items()}
        plan.update(tem_b=True, geometry="split", mode="micro_probe", round_only=True,
                    current_A=currents, pencil={"edge_mrad": 1.e-9})
        self.assertTrue(normal.matches_b_projector(report, self.profile))
        self.assertFalse(normal.matches_relay(report, self.profile))
        for alteration in (dict(tem_b=False), dict(round_only=False), dict(field_sha256="other"),
                           dict(pencil={"edge_mrad": 30.}), dict(foil_diameter_um=50.),
                           dict(split=dict(plan["split"], return_plate=False))):
            self.assertFalse(normal.matches_b_projector(dict(report, illumination=plan | alteration), self.profile))
        plan["current_A"] = set_lenses(currents, dict(OL=-11.714))
        plan["lenses_A"] = read_lenses(plan["current_A"])
        self.assertFalse(normal.matches_tem_b(report, self.profile))

    def test_bare_and_explicit_profile_replays_use_the_gui_launch(self):
        args = illumination.parse_args(["new", *normal.dual_gap_options()])
        self.assertEqual(vars(args), vars(illumination.parse_args(["new"])))
        self.assertEqual((args.count, args.seed, args.aperture_um), (100000, 1249, 100.))
        self.assertTrue(args.split_return)
        self.assertEqual(args.pitch_mm, .5)
        self.assertFalse(args.split or args.manual or args.tecnai or args.focus_lens)
        with patch.object(illumination, "run") as run, patch.object(replay, "limit_worker"):
            for command in (["new"], ["new", "--profile", str(self.manifest)]):
                replay.main(command)
                self.assertTrue(run.call_args.kwargs["flat_output"])
                self.assertEqual(vars(run.call_args.args[0]), vars(args))
            replay.main(["new", "--count", "4096", "--seed", "93"])
            custom = run.call_args.args[0]
            self.assertEqual((custom.count, custom.seed, custom.relay), (4096, 93, normal.relay_path()))
            replay.main(["new", "--tecnai"])
            shared = illumination.parse_args(["new", *normal.options()])
            self.assertTrue(shared.tecnai)
            self.assertFalse(shared.split_return)
            self.assertEqual(vars(run.call_args.args[0]), vars(shared))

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

    def test_dual_gap_relay_overrides_are_absolute_and_isolated(self):
        from temsim.fem.illumination import set_lenses
        folder = Path(self.enterContext(TemporaryDirectory()))
        path = folder / "dual_gap.json"
        pair = dict(C1=-7.5, C2=-.8)
        config = dict(schema="c12-dual-gap-v1", current_A=pair)
        path.write_text(json.dumps(config), encoding="utf-8")
        installed = normal.configured_currents(self.profile)
        expected = set_lenses(installed, pair)
        self.assertEqual(normal.dual_gap_drives(self.profile, path), expected)
        overrides = {"qpolx": 0., "probe_hp2_hexapole": 11.8, "probe_tl12_lens": -96.,
                     **{key: -12.1 for key in installed if key.startswith("objective_lens/")}}
        path.write_text(json.dumps(config | dict(relay_current_A=overrides)), encoding="utf-8")
        self.assertEqual(normal.dual_gap_drives(self.profile, str(path)), expected | overrides)
        self.assertEqual(normal.dual_gap_settings(self.profile, path)["current_A"],
                         self.profile["current_A"] | expected | overrides)
        self.assertEqual(normal.configured_currents(self.profile), installed)
        for invalid in (None, [], {"qpolx": True}, {"qpolx": np.nan}, {"qpolx": "1.2"},
                        {"condenser_lens_1/physical-pack-0": -10.}, {"projector_lens_1": 1.},
                        {"objective_lens/physical-pack-4": installed["objective_lens/physical-pack-4"]},
                        {"objective_lens/physical-pack-4": -12.1, "objective_lens/physical-pack-5": -12.}):
            with self.subTest(invalid=invalid):
                path.write_text(json.dumps(config | dict(relay_current_A=invalid)), encoding="utf-8")
                with self.assertRaises(ValueError):
                    normal.dual_gap_drives(self.profile, path)

    def test_relay_identity_includes_the_B_corrector_and_ignores_it_for_tecnai(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        pair = dict(C1=-7., C2=-1.)
        with patch("temsim.fem.split_condenser.dual_gap_configuration", return_value=(pair, {"qpolx": .01})):
            report = make_trace(folder, self.profile, dual_gap=True)
            self.assertTrue(normal.matches_relay(report, self.profile))
            self.assertEqual(normal.verify(folder, self.profile, dual_gap=True), report)
        with patch("temsim.fem.split_condenser.dual_gap_configuration", return_value=(pair, {"qpolx": .02})):
            self.assertFalse(normal.matches_relay(report, self.profile))
            with self.assertRaisesRegex(ValueError, "relay or field"):
                normal.verify(folder, self.profile, dual_gap=True)
        with patch("temsim.fem.split_condenser.dual_gap_configuration", side_effect=AssertionError):
            report = make_trace(folder, self.profile)
            self.assertTrue(normal.matches_relay(report, self.profile))
            self.assertEqual(normal.verify(folder, self.profile), report)

    def test_default_dual_gap_requires_four_measured_column_crossovers(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        report = make_trace(folder, self.profile, dual_gap=True)
        report["relative_crossovers"]["intervals"]["test"]["waist_z_mm"].pop()
        (folder / "result.json").write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "crossover"):
            normal.verify(folder, self.profile, dual_gap=True)

    def test_dual_gap_manual_drive_uses_new_section_without_automatic_refocus(self):
        from temsim.fem.illumination import set_lenses
        folder = Path(self.enterContext(TemporaryDirectory())) / "trial"
        args = illumination.parse_args([str(folder), "--split-return", "--current", "C1=0.25", "--propose-only"])
        settings = normal.configured_currents(self.profile)
        table, mesh = object(), dict(radius=np.zeros(2))
        pair, relay = dict(C1=-7., C2=-.75), dict(qpoly=-.023, probe_hp1_hexapole=6.5)
        with (patch("temsim.fem.split_condenser.dual_gap_configuration", return_value=(pair, relay)),
              patch.object(illumination, "prepare_population", return_value=(mesh, table, None)),
              patch.object(illumination, "effective_source_mm", return_value=70.),
              patch.object(illumination, "restrict_aperture", return_value=100.),
              patch.object(illumination, "Condenser", side_effect=AssertionError("unexpected zoom")),
              patch.object(illumination, "WindowStudy") as original,
              patch("temsim.fem.split_condenser.SplitCondenser") as split,
              patch.object(illumination, "compose_field", return_value=dict(field_sha="fresh")) as compose):
            split.return_value.study.currents = {k: self.profile["current_A"][k] for k in settings}
            split.return_value.summary.return_value = dict(return_plate=True)
            illumination.run(args)
        original.assert_not_called()
        split.assert_called_once_with(self.profile, table, pitch_mm=.5, return_plate=True, session=None,
                                      keep_study=True)
        expected = set_lenses(settings | relay, dict(C1=.25, C2=-.75))
        compose.assert_called_once_with(split.return_value.study, expected, split.return_value, round_only=False)
        plan = load_profile(folder / "nano_probe" / "proposal.json")
        self.assertEqual(plan["geometry"], normal.DUAL_GAP)
        self.assertEqual(plan["current_A"], expected)
        self.assertIsNone(plan["focus_calibration"])
        self.assertIsNone(plan["pencil"])

    def test_dual_gap_requires_a_pair_of_fields_and_cannot_reuse_a_shared_gap_trace(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        report = make_trace(folder, self.profile, dual_gap=True)
        self.assertTrue(normal.matches_relay(report, self.profile))
        self.assertEqual(normal.verify(folder, self.profile, dual_gap=True), report)
        with self.assertRaises(ValueError):
            normal.verify(folder, self.profile)
        split = report["illumination"]["split"]
        for bad in (dict(return_plate=False), dict(pitch_mm=1.), dict(basis_sha256=["a"*64]*2)):
            with self.subTest(bad=bad):
                plan = dict(report["illumination"], split=split | bad)
                self.assertFalse(normal.matches_relay(dict(illumination=plan), self.profile))
                (folder / "proposal.json").write_text(json.dumps(plan), encoding="utf-8")
                with self.assertRaisesRegex(ValueError, "Dual-gap"):
                    normal.verify(folder, self.profile, dual_gap=True)
        make_trace(folder, self.profile)
        with self.assertRaisesRegex(ValueError, "Dual-gap"):
            normal.verify(folder, self.profile, dual_gap=True)

    def test_current_run_uses_absolute_angular_weights(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        expected = make_trace(folder, self.profile)
        report = normal.verify(folder, self.profile)
        self.assertEqual(report, expected)
        self.assertEqual(report["source_sampling"]["runs"], [
            dict(emitted=size, seed=1249+i) for i, size in enumerate((65536, 32768, 1024, 512, 128, 32))
        ])
        measurement = report["geometric_screen"]
        self.assertEqual(measurement["status"], "MEASURED")
        self.assertNotIn("criteria", measurement)
        self.assertEqual(measurement["statistics"]["d95_nm"], report["geometric_probe"]["d95_nm"])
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

    def test_haadf_grid_follows_the_active_insert_unless_explicitly_selected(self):
        active = dict(illumination=dict(geometry=normal.DUAL_GAP, mode=normal.MODE))
        self.assertEqual(normal.haadf_pixels(active), 768)
        self.assertEqual(normal.haadf_pixels(active, 512), 512)
        for previous in ({}, dict(illumination=dict(geometry="installed")),
                         dict(illumination=dict(geometry="split"))):
            self.assertEqual(normal.haadf_pixels(previous), 512)
            self.assertEqual(normal.haadf_pixels(previous, 1024), 1024)

    def test_statistics_and_haadf_accept_the_same_normal_population(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        result = make_trace(tmp / "population", self.profile, dual_gap=True)
        with (patch.object(population_trace, "limit_worker"),
              patch.object(illumination, "run_dual_gap", return_value=result.copy()) as run):
            output = Path(tmp) / "stats.json"
            population_trace.main([str(output)])
            self.assertEqual(run.call_args.kwargs, dict(count=100000, seed=1249, gun_cache=None))
            stats = load_profile(output)
            self.assertEqual(stats["illumination"], result["illumination"])
            relay = stats["relay_trial"]["current_A"]
            self.assertEqual(len(relay), 16)
            self.assertEqual(relay, {key: result["illumination"]["current_A"][key] for key in relay})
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
