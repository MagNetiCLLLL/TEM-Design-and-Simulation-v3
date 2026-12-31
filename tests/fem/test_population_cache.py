"""Small synthetic gun callbacks exercise cache validation without FEM solutions."""
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import population_trace as trace
from tools.nanoprobe_total_field.gun_exit_cache import GunSession


class GunCacheTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "new" / "gun.npz"
        names = ("original_source", "source_profile", "electrodes", "electric_fem", "gun_table", "column_table")
        self.profile = dict(assets={name: dict(sha256=name) for name in names}, electrode_request_sha256="E",
                            source_phase_current_sha256="source", source_current_uA=16.)
        self.inputs = dict(phase=np.arange(96.).reshape(16, 6), weights=np.ones(16),
                           electric=(np.arange(4.), np.array([2, 3])),
                           magnetic=(np.arange(12.), np.arange(3.)), stops=np.zeros((1, 4)), exit_m=.45)
        self.events = np.array([-2, 0, -1, -1]*4, dtype=np.int32)
        self.states = np.arange(160.).reshape(16, 10)
        self.states[:, 2] = .45

        def transport(phase, ef, bf, stops, z, n_plot, step, gun_exit_m):
            return self.events, self.states, np.zeros((n_plot, len(z), 2))

        self.engine = self.enterContext(patch.object(trace, "transport", side_effect=transport))
        self.enterContext(redirect_stdout(StringIO()))

    def run_gun(self, **changes):
        options = dict(step=.5, record=False, seed=17, **self.inputs)
        options.update(changes)
        return trace.cached_gun(self.path, self.profile, trace._gun, **options)

    def test_only_gun_survivors_persist_and_column_can_change(self):
        def launches(profile, sizes, repeats, seed, *, gun_trace, original_population):
            events, states, report = gun_trace(**self.inputs)
            entering = np.flatnonzero(events == -1)
            return (dict(gun_crossovers=report), {}, states[entering], entering, [],
                    np.ones(16), np.arange(16), None)

        with patch.object(trace, "prepare_launches", launches):
            first = trace.prepare_population(self.profile, count=16, gun_cache=self.path)
            self.profile["assets"]["column_table"]["sha256"] = "changed"
            second = trace.prepare_population(self.profile, count=16, gun_cache=self.path)
        self.engine.assert_called_once()
        self.assertIsInstance(second[0]["gun_crossovers"], dict)
        self.assertEqual(first[0], second[0])
        np.testing.assert_array_equal(first[2], second[2])
        np.testing.assert_array_equal(first[3], second[3])
        with np.load(self.path, allow_pickle=False) as data:
            np.testing.assert_array_equal(data["survivors"], self.states[self.events == -1])
            np.testing.assert_array_equal(data["events"], self.events)

    def test_private_session_partitions_launches_and_recovers_a_damaged_result(self):
        directory = self.path.parent / "session"
        self.path = GunSession(directory)
        fresh = self.run_gun()
        cached = self.run_gun()
        self.assertEqual(self.engine.call_count, 1)
        survived = self.events == -1
        np.testing.assert_array_equal(fresh[1][survived], cached[1][survived])
        self.assertTrue(np.isnan(cached[1][~survived]).all())
        first, = directory.glob("*.npz")
        original = first.read_bytes()
        self.run_gun(seed=131)
        self.run_gun(phase=self.inputs["phase"][::-1])
        self.profile["assets"]["column_table"]["sha256"] = "different-column"
        self.run_gun()
        self.assertEqual(self.engine.call_count, 3)
        self.assertEqual(len(list(directory.glob("*.npz"))), 3)
        self.assertEqual(first.read_bytes(), original)
        for damage in (b"interrupted", next(p for p in directory.glob("*.npz") if p != first).read_bytes()):
            first.write_bytes(damage)
            repaired = self.run_gun()
            self.run_gun()
            np.testing.assert_array_equal(fresh[1], repaired[1])
        self.assertEqual(self.engine.call_count, 5)

    def test_session_write_failure_retains_fresh_results_and_never_masks_solver_failures(self):
        self.path = GunSession(self.path.parent)
        with patch("tools.nanoprobe_total_field.gun_exit_cache.os.replace", side_effect=OSError("no space")):
            np.testing.assert_array_equal(self.run_gun()[0], self.events)
        with patch.object(trace, "transport", side_effect=ValueError("physical failure")) as solver:
            with self.assertRaisesRegex(ValueError, "physical failure"):
                self.run_gun()
            solver.assert_called_once()

    def test_session_flag_is_exclusive_and_requires_the_b_column(self):
        from tools.nanoprobe_total_field.illumination import parse_args
        args = parse_args(["trial", "--split-return", "--gun-cache-dir", "session"])
        self.assertEqual(args.gun_cache_dir, Path("session"))
        self.assertIsNone(args.gun_cache)
        for options in (["--tecnai"], ["--split-return", "--gun-cache", "manual.npz"]):
            with self.subTest(options=options), redirect_stderr(StringIO()), self.assertRaises(SystemExit):
                parse_args(["trial", "--gun-cache-dir", "session", *options])

    def test_input_changes_never_replace_an_existing_cache(self):
        self.run_gun()
        original = self.path.read_bytes()
        for key, value in dict(phase=self.inputs["phase"][::-1], weights=np.arange(16.),
                               electric=(np.arange(4.), np.array([2, 4])),
                               magnetic=(np.arange(12.), np.arange(3.)*2),
                               stops=np.ones((1, 4)), exit_m=.44, step=1., seed=9, record=True).items():
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "identity"):
                self.run_gun(**{key: value})
        self.profile["assets"]["gun_table"]["sha256"] = "different"
        with self.assertRaisesRegex(ValueError, "identity"):
            self.run_gun()
        self.assertEqual(self.path.read_bytes(), original)
        self.engine.assert_called_once()

    def test_invalid_states_and_corrupt_archives_are_rejected(self):
        self.states[2, 2] = .4
        with self.assertRaisesRegex(ValueError, "Invalid gun exit"):
            self.run_gun()
        self.assertFalse(self.path.exists())
        self.states[2, 2] = .45
        self.run_gun()
        with np.load(self.path, allow_pickle=False) as data:
            payload = dict(data)
        payload["survivors"][0, 0] += 1
        np.savez(self.path, **payload)
        with self.assertRaisesRegex(ValueError, "checksum"):
            self.run_gun()
        self.path.write_bytes(b"damaged")
        with self.assertRaises(ValueError):
            self.run_gun()
        self.assertEqual(self.engine.call_count, 2)
        self.assertEqual(self.path.read_bytes(), b"damaged")

    def test_publication_never_overwrites_a_concurrent_writer(self):
        solve = self.engine.side_effect

        def concurrent(*args, **kwargs):
            self.path.parent.mkdir()
            self.path.write_bytes(b"published during trace")
            return solve(*args, **kwargs)

        self.engine.side_effect = concurrent
        with self.assertRaises(FileExistsError):
            self.run_gun()
        self.assertEqual(self.path.read_bytes(), b"published during trace")
