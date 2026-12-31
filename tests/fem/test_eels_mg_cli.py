"""Murphy-Good source identity, vacuum handoff and survey dispatch."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from temsim.fem import illumination_mesh, normal_default
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.physics import mg_emission
from tools.nanoprobe_total_field import eels_column as column, eels_joint as worker, eels_mono


class MGSourceTests(TestCase):
    def test_recipe_and_packet_reject_a_different_law_or_physics(self):
        profile = load_profile(default_fem_profile())
        recipe = column._sampling(1_179_648, 903, mg_feg=True)
        self.assertEqual(recipe["method"], mg_emission.METHOD)
        self.assertEqual(sum(r["emitted"] for r in recipe["runs"]), 1_179_648)
        self.assertEqual(recipe, mg_emission.sampling(1_179_648, 903))
        digest = column._input_digest(profile, vacuum=True, cold_sampling=recipe)
        record = dict(
            emitted=1_179_648, illumination_seed=903, source_sampling=recipe,
            source_sha256=profile["source_phase_current_sha256"], column_inputs_sha256=digest,
            specimen=dict(model="vacuum"),
        )
        packet = dict(cold_feg_inputs_sha256=np.asarray(digest))
        self.assertTrue(column.verify_source(record, packet))
        self.assertEqual(column._record_options(record), {"mg_feg": True})
        for changed, data in (
            (record, {}),
            (dict(record, illumination_seed=904), packet),
            (dict(record, specimen=dict(model="silicon")), packet),
            (dict(record, source_sampling=dict(recipe, temperature_K=99)), packet),
            (dict(record, source_sampling=column._sampling(1_179_648, 903, cold_feg=True)), packet),
        ):
            with self.assertRaises(ValueError):
                column.verify_source(changed, data)

    def test_direct_and_paired_verify_mg_before_projector_solution(self):
        with (
            TemporaryDirectory() as root,
            patch("tools.nanoprobe_total_field.illumination.run_dual_gap") as launch,
            patch.object(eels_mono.eels_volume, "read"),
            patch.object(normal_default, "verify", side_effect=ValueError("wrong source")) as check,
            patch.object(column.eels_relay, "assembly") as build,
        ):
            for name, operation, options in (
                ("column", column.run_column, dict(vacuum=True)),
                ("paired", eels_mono.paired, dict(field=Path(root) / "field.npz")),
            ):
                with self.assertRaisesRegex(ValueError, "wrong source"):
                    operation(Path(root) / name, emitted=1_179_648, source_seed=9, mg_feg=True, **options)
                self.assertEqual(launch.call_args.kwargs, dict(count=1_179_648, seed=9, mg_feg=True))
                self.assertEqual(check.call_args.kwargs, dict(dual_gap=True, emitted=1_179_648, seed=9, mg_feg=True))
                self.assertEqual(launch.call_args.args[0], check.call_args.args[0])
                build.assert_not_called()

    def test_projector_handoff_uses_mg_mesh_verification(self):
        with (
            patch.object(illumination_mesh, "load_profile", side_effect=[{}, dict(count=131072, seed=53)]),
            patch.object(illumination_mesh, "verify_inputs", return_value={}),
            patch.object(normal_default, "verify", side_effect=StopIteration) as verify,
            self.assertRaises(StopIteration),
        ):
            column.continue_trace("unused", "beam", {}, None, None, vacuum=True, mono=True, mg_feg=True)
        self.assertTrue(verify.call_args.kwargs["mg_feg"])
        self.assertFalse(verify.call_args.kwargs["cold_feg"])
        self.assertEqual(verify.call_args.kwargs["emitted"], 131072)

    def test_laws_are_exclusive_and_require_vacuum(self):
        with self.assertRaisesRegex(ValueError, "requires vacuum"):
            column.run_column("unused", mg_feg=True)
        with self.assertRaisesRegex(ValueError, "only one"):
            column._sampling(100000, cold_feg=True, mg_feg=True)
        with TemporaryDirectory() as root, patch("sys.stderr", Mock()):
            for entry in (worker.main, column.main, eels_mono.main):
                args = ["worker", str(Path(root) / "new"), "--mg-feg"]
                if entry != eels_mono.main:
                    with patch("sys.argv", args), self.assertRaises(SystemExit):
                        entry()
                    args.append("--vacuum")
                with patch("sys.argv", args + ["--cold-feg"]), self.assertRaises(SystemExit):
                    entry()

    def test_single_exposure_forwards_mg_without_survey(self):
        with TemporaryDirectory() as root:
            dest = Path(root) / "exposure"
            with (
                patch("sys.argv", ["worker", str(dest), "--vacuum", "--mg-feg", "--mono"]),
                patch.object(worker, "limit_worker"),
                patch("temsim.fem.eels_mesh.load"),
                patch.object(column, "run_column", side_effect=StopIteration) as run,
                self.assertRaises(StopIteration),
            ):
                worker.main()
            run.assert_called_once_with(
                dest.with_name("exposure-column"), emitted=100_000, vacuum=True, mono=True, mg_feg=True,
            )

    def test_only_survey_owns_new_destination(self):
        survey = Mock()
        with (
            TemporaryDirectory() as root,
            patch.object(worker, "limit_worker"),
            patch.dict("sys.modules", {"tools.nanoprobe_total_field.eels_mg": Mock(survey=survey)}),
            patch.object(column, "run_column") as run,
            patch.object(eels_mono.eels_volume, "read") as read,
            patch.object(eels_mono.eels_joint, "expose") as expose,
            patch("sys.stderr", Mock()),
        ):
            dest = Path(root) / "parent" / "survey"
            args = ["worker", str(dest), "--survey", "--mg-feg", "--vacuum", "--stable-focus",
                    "--dispersion", "13280"]
            for invalid in (
                [a for a in args if a != "--mg-feg"], [a for a in args if a != "--vacuum"],
                [a for a in args if a != "--stable-focus"], [*args[:-1], "480"],
                [*args, "--mono"], [*args, "--column", root], [*args, "--slit-ev", "0.4"], [*args, "--full-gap"],
            ):
                with patch("sys.argv", invalid), self.assertRaises(SystemExit):
                    worker.main()
            survey.assert_not_called()
            with patch("sys.argv", args):
                worker.main()
            survey.assert_called_once_with(
                dest, beam=None, field=None, emitted=100000, source_seed=normal_default.SEED,
            )
            self.assertTrue(dest.parent.is_dir())
            self.assertFalse(dest.exists())
            with patch("sys.argv", args + ["--field", "field.npz", "--emitted", "1179648", "--source-seed", "97"]):
                worker.main()
            survey.assert_called_with(
                dest, beam=None, field=Path("field.npz"), emitted=1_179_648, source_seed=97,
            )
            dest.mkdir()
            with patch("sys.argv", args), self.assertRaises(SystemExit):
                worker.main()
            self.assertEqual(survey.call_count, 2)
            run.assert_not_called()
            read.assert_not_called()
            expose.assert_not_called()
