"""MG emitter matching is local to Normal B and bound to every EELS record."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from temsim.fem import illumination_mesh, normal_default as normal, split_condenser
from temsim.fem.illumination import read_lenses
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.physics.mg_emission import METHOD
from tools.nanoprobe_total_field import eels_column, illumination


class MatchedRelayTests(TestCase):
    def setUp(self):
        self.profile = load_profile(default_fem_profile())
        self.root = Path(self.enterContext(TemporaryDirectory()))
        physics = self.root / "configs/physics"
        physics.mkdir(parents=True)
        source = normal.project_root() / "configs/physics"
        for filename in ("fem_normal.json", "normal_projector_cartridge.json"):
            (physics / filename).write_bytes((source / filename).read_bytes())
        self.path = physics / "mg_normal.json"
        self.config = load_profile(source / "dual_gap.json")
        # Use a visibly different relay without needing a field solve.
        self.config["relay_current_A"]["adapter_lens"] += .01
        self.path.write_text(json.dumps(self.config), encoding="utf8")
        self.enterContext(patch.object(normal, "project_root", return_value=self.root))

    def test_matched_drives_require_all_correctors_and_the_projector_objective(self):
        ordinary = normal.dual_gap_drives(self.profile)
        matched = normal.mg_relay(self.profile)["current_A"]
        self.assertEqual(len(matched), 18)
        self.assertNotEqual(matched, ordinary)
        self.assertEqual(read_lenses(matched)["OL"], read_lenses(ordinary)["OL"])
        self.assertEqual(matched, normal.dual_gap_drives(self.profile, self.path))
        overrides = self.config["relay_current_A"]
        removed = overrides.pop("qpolx")
        self.path.write_text(json.dumps(self.config), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "complete matched"):
            normal.mg_relay(self.profile)
        overrides["qpolx"] = removed
        for k in overrides:
            if k.startswith("objective_lens/"):
                overrides[k] += .05
        self.path.write_text(json.dumps(self.config), encoding="utf8")
        with self.assertRaisesRegex(ValueError, "objective current"):
            normal.mg_relay(self.profile)
        self.path.unlink()
        with self.assertRaises(FileNotFoundError):
            normal.mg_relay(self.profile)
        self.assertEqual(ordinary, normal.dual_gap_drives(self.profile))

    def test_only_regulated_launch_selects_matched_relay(self):
        args = illumination.parse_args([str(self.root / "proposal"), *normal.dual_gap_options(), "--propose-only"])
        split = dict(schema="split-condenser-v2", return_plate=True, pitch_mm=.5,
                     basis_sha256=["a"*64, "b"*64], section_local_zr_mm={"midplate": []})
        with (
            patch.object(illumination_mesh, "verify_inputs", return_value={"lock": True}),
            patch.object(illumination, "prepare_population", return_value=({"radius": np.ones(2)}, {}, None)),
            patch.object(illumination, "effective_source_mm", return_value=71.),
            patch.object(illumination, "WindowStudy") as study,
            patch.object(illumination, "compose_field", return_value={"field_sha": "example"}),
            patch.object(illumination, "restrict_aperture", return_value=100.),
            patch.object(split_condenser, "SplitCondenser") as condenser,
        ):
            condenser.return_value.study.currents = normal.configured_currents(self.profile)
            condenser.return_value.summary.return_value = split
            for law in ("regulated", "young", "quadrature"):
                args.output = self.root / law
                illumination.run(args, flat_output=True, mg_feg=law == "regulated", cold_feg=law == "young")
                study.assert_not_called()
                plan = load_profile(args.output / "proposal.json")
                self.assertEqual("relay_id" in plan, law == "regulated")
                expected = (normal.mg_relay(self.profile)["current_A"] if law == "regulated"
                            else normal.dual_gap_drives(self.profile))
                self.assertEqual(plan["current_A"], expected)
                report = dict(illumination=plan, source_sampling=dict(method=METHOD if law == "regulated" else law))
                self.assertTrue(normal.matches_b_projector(report, self.profile))
                report["source_sampling"]["method"] = "young" if law == "regulated" else METHOD
                self.assertFalse(normal.matches_b_projector(report, self.profile))

    def test_archive_verifies_legacy_and_matched_digests_without_cross_loading(self):
        recipe = eels_column._sampling(100_000, 1234, mg_feg=True)
        common = dict(emitted=100_000, illumination_seed=1234, source_sampling=recipe,
                      source_sha256=self.profile["source_phase_current_sha256"], specimen=dict(model="vacuum"))
        relay = normal.mg_relay(self.profile)
        def packet(**extra):
            digest = eels_column._input_digest(self.profile, vacuum=True, cold_sampling=recipe, **extra)
            return dict(common, **extra, column_inputs_sha256=digest), dict(cold_feg_inputs_sha256=np.asarray(digest))
        old, a = packet()
        new, b = packet(mg_relay=relay)
        self.assertTrue(eels_column.verify_source(old, a, profile=self.profile))
        self.assertTrue(eels_column.verify_source(new, b, profile=self.profile))
        for record, data in ((old, b), (new, a), (dict(old, mg_relay=relay), a), (dict(old, mg_relay=None), a)):
            with self.assertRaises(ValueError):
                eels_column.verify_source(record, data, profile=self.profile)
        self.config["current_A"]["C1"] += .001
        self.path.write_text(json.dumps(self.config), encoding="utf8")
        self.assertTrue(eels_column.verify_source(old, a, profile=self.profile))
        with self.assertRaisesRegex(ValueError, "matched relay"):
            eels_column.verify_source(new, b, profile=self.profile)
