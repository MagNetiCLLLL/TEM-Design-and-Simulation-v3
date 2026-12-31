"""Check the fixed-B field session and synchronous RK4 validation."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from temsim.fem import illumination_session as session
from temsim.physics.condenser_geometry_study import Pack
from tools.nanoprobe_total_field import population_trace as population


class IlluminationSessionTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.version = self.enterContext(patch("temsim.calculation_manifest.solver_source_identity",
                                               return_value="solver-1"))
        self.axes = (np.arange(5.), np.arange(6.))
        self.packs = [Pack(0., 1., 1., 2., 100), Pack(2., 3., 1., 2., 50)]
        self.solve = Mock(return_value=tuple(
            SimpleNamespace(bz_t=np.full((5, 6), x), relative_residual=1e-13) for x in (0.25, -0.5)))

    def fields(self, *, mu=2000., section=None, axes=None):
        return session.split_maps(self.folder, axes or self.axes, section or {}, self.packs, mu, self.solve)

    def test_column_session_recovers_input_arrays_and_preserves_order(self):
        source = self.folder / "compressed.npz"
        expected = {"a": np.arange(24.).reshape(2, 3, 4), "b": np.array([[1., -0.]])}
        np.savez_compressed(source, **expected)

        def check(identity="first", folder=self.folder):
            with session.winding_basis(folder, source, identity, tuple(expected)) as data:
                for name, arr in expected.items():
                    self.assertEqual(data[name].shape, arr.shape)
                    self.assertEqual(data[name].dtype, arr.dtype)
                    self.assertEqual(data[name].tobytes(), arr.tobytes())

        check(folder=None)
        self.assertFalse(list(self.folder.glob("windings-*")))
        check()
        path, = self.folder.glob("windings-*")
        with patch.object(session.np, "load", wraps=np.load) as read:
            check()
            read.assert_called_once()
            opened = read.call_args.args[0]
            self.assertEqual(opened if isinstance(opened, Path) else Path(opened.name), path)
            self.assertFalse(read.call_args.kwargs["allow_pickle"])
        with np.load(path, allow_pickle=False) as data:
            packet = dict(data)
        packet["b"][0, 1] = 0.  # Even an edited sign bit invalidates the packet.
        np.savez(path, **packet)
        check()
        path.write_bytes(b"PK")
        check()
        check(identity="replacement")
        self.assertEqual(len(list(self.folder.glob("windings-*"))), 2)

    def test_failed_window_validation_does_not_publish_fields(self):
        source = self.folder / "basis.npz"
        np.savez_compressed(source, a=np.arange(4.))
        with self.assertRaisesRegex(ValueError, "window"):
            with session.winding_basis(self.folder, source, "first", ("a",)):
                raise ValueError("Invalid window")
        self.assertFalse(list(self.folder.glob("windings-*")))

    def test_maps_hold_only_linear_basis_and_change_with_physical_inputs(self):
        first = self.fields()
        second = self.fields()
        self.solve.assert_called_once()
        for x, y in zip(first, second):
            np.testing.assert_array_equal(x.bz_t.view(np.uint8), y.bz_t.view(np.uint8))
            self.assertEqual(x.relative_residual, y.relative_residual)
            self.assertIs(y.r_m, self.axes[0])
            self.assertIs(y.z_m, self.axes[1])
        self.fields(mu=2001.)
        self.fields(axes=(np.nextafter(self.axes[0], np.inf), self.axes[1]))
        self.fields(section={"pole": [[1., 2.]]})
        self.packs.reverse()
        self.fields()
        self.version.return_value = "solver-2"
        self.fields()
        self.assertEqual(self.solve.call_count, 6)

    def test_missing_truncated_and_corrupt_sessions_recompute(self):
        self.fields()
        path, = self.folder.glob("*.npz")
        with np.load(path, allow_pickle=False) as packet:
            fields = dict(packet)
        self.assertEqual(set(fields), {"bz", "residuals", "identity", "checksum"})
        fields["bz"][1, 3, 2] *= 1.1
        np.savez(path, **fields)
        self.assertEqual(self.fields()[1].bz_t[3, 2], -0.5)
        path.write_bytes(b"interrupted")
        self.fields()
        self.fields()
        self.assertEqual(self.solve.call_count, 3)

    def test_installed_batch_checks_scalar_endpoints_losses_and_paths(self):
        from tests.fem.test_inner_batch import inputs
        state, energy, z, radius, obs, field, scales, ep, r2, factor, polar, _, inner = inputs(n=25)
        mesh = dict(batch_fixed_b=True, z=z, radius=radius)
        values = state, energy, field, scales, ep, r2, factor, polar
        reference = (state.copy(), np.zeros(len(state), np.int64), np.zeros((len(state), len(obs), 2)))
        with (patch.object(population, "column_inputs", return_value=values),
              patch.object(population, "inner_coefficients", return_value=inner),
              patch.object(population, "_trace_column", return_value=tuple(x[:16] for x in reference)),
              patch("temsim.physics.fem_inner_batch.trace_batch", return_value=reference) as batch):
            population._column(mesh, {}, None, obs)
            self.assertTrue(batch.call_args.kwargs["vector"])
            for index in range(3):
                wrong = [x.copy() for x in reference]
                wrong[index][0] += 1
                batch.return_value = wrong
                with self.assertRaisesRegex(ValueError, "scalar B trajectories"):
                    population._column(mesh, {}, None, obs)
