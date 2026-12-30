"""The optional vacuum source must agree across the gun, column and detector."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from temsim.fem import eels_joint, normal_default
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.physics.cold_feg_sampling import METHOD
from tools.nanoprobe_total_field import eels_column as column, eels_joint as worker, eels_mono


class ColdSourceTests(TestCase):
    def receipt(self, seed=39017, *, cold_feg=True, mono=False):
        profile = load_profile(default_fem_profile())
        recipe = column._sampling(1_048_576, seed, cold_feg=cold_feg)
        digest = column._input_digest(
            profile, vacuum=True, mono=mono, cold_sampling=recipe if cold_feg else None
        )
        record = dict(
            emitted=1_048_576, illumination_seed=seed, source_sampling=recipe,
            source_sha256=profile["source_phase_current_sha256"], column_inputs_sha256=digest,
            specimen=dict(model="vacuum", **({"mono_ev": 300000.0} if mono else {})),
        )
        packet = dict(cold_feg_inputs_sha256=np.asarray(digest)) if cold_feg else {}
        return record, packet

    def test_packet_binds_source_law_batches_and_object_plane(self):
        record, packet = self.receipt()
        self.assertTrue(column.verify_source(record, packet))
        self.assertEqual(record["source_sampling"]["method"], METHOD)
        self.assertEqual(record["source_sampling"]["runs"], [
            dict(emitted=131_072, seed=39017 + i) for i in range(8)
        ])
        legacy, old = self.receipt(cold_feg=False)
        self.assertFalse(column.verify_source(legacy, old))
        for wrong, data in (
            (legacy, packet), (record, old), (self.receipt(39018)[0], packet),
            (self.receipt(mono=True)[0], packet), (dict(record, illumination_seed=39018), packet),
            (dict(record, specimen={"model": "silicon"}), packet),
            (dict(record, source_sampling=dict(record["source_sampling"], temperature_K=99)), packet),
            (dict(record, source_sampling={"method": "unknown"}), packet),
        ):
            with self.assertRaises(ValueError):
                column.verify_source(wrong, data)

    def test_detector_rejects_changed_source_even_with_valid_vacuum_data(self):
        r, _ = self.receipt(39018)
        _, a = self.receipt()
        report = dict(schema=eels_joint.VACUUM_SCHEMA, column=r)
        with (
            patch.object(eels_joint, "_read", return_value=(report, a)),
            patch("temsim.fem.eels_vacuum.verify"),
            self.assertRaisesRegex(ValueError, "source or column inputs"),
        ):
            eels_joint.load_result("in-memory")

    def test_cold_emission_is_opt_in_and_vacuum_only(self):
        with self.assertRaisesRegex(ValueError, "requires vacuum"):
            column.run_column("unused", cold_feg=True)
        with TemporaryDirectory() as root:
            out = Path(root) / "exposure"
            argv = ["eels_joint", str(out), "--cold-feg"]
            for extra in ([], ["--vacuum", "--column", str(root)]):
                with patch("sys.argv", argv + extra), patch("sys.stderr", Mock()), self.assertRaises(SystemExit):
                    worker.main()
            with (
                patch("sys.argv", argv + ["--vacuum", "--mono"]),
                patch.object(worker, "limit_worker"),
                patch("temsim.fem.eels_mesh.load"),
                patch.object(column, "run_column", side_effect=StopIteration) as run,
                self.assertRaises(StopIteration),
            ):
                worker.main()
            run.assert_called_once_with(
                out.with_name("exposure-column"), emitted=100_000, vacuum=True, mono=True, cold_feg=True
            )

    def test_direct_and_paired_launch_verify_the_requested_source(self):
        with (
            TemporaryDirectory() as root,
            patch("tools.nanoprobe_total_field.illumination.run_dual_gap") as launch,
            patch.object(eels_mono.eels_volume, "read"),
            patch.object(normal_default, "verify", side_effect=ValueError("wrong source")) as check,
            patch.object(column.eels_relay, "assembly") as build,
        ):
            for name, operation, options in (
                ("direct", column.run_column, dict(vacuum=True)),
                ("paired", eels_mono.paired, dict(field=Path(root) / "field.npz")),
            ):
                with self.assertRaisesRegex(ValueError, "wrong source"):
                    operation(Path(root) / name, emitted=1_048_576, source_seed=9, cold_feg=True, **options)
                self.assertEqual(launch.call_args.kwargs, dict(count=1_048_576, seed=9, cold_feg=True))
                self.assertEqual(check.call_args.kwargs, dict(dual_gap=True, emitted=1_048_576, seed=9, cold_feg=True))
                self.assertEqual(launch.call_args.args[0], check.call_args.args[0])
                build.assert_not_called()
