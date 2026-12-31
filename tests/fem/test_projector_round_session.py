"""Round projector units are local to a verified solve and checked against fresh loads."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.sparse import diags

from temsim.fem import projector_field as field, projector_mesh, projector_session as session


class RoundSessionTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.source = self.enterContext(patch("temsim.calculation_manifest.solver_source_identity",
                                              return_value="solver"))
        self.solve = self.enterContext(patch.object(field, "spsolve", wraps=field.spsolve))
        self.matrix = diags([2., 3., 4., 5.], format="csr")
        self.rhs = np.arange(1., 21.).reshape(4, 5)
        self.identity = dict(mesh_id="fixed", connectivity_sha256="nodes")

    def run_unit(self):
        return field._round_solution(self.matrix, self.rhs, self.identity)

    def test_scope_and_identity(self):
        self.run_unit()
        self.assertFalse(list(self.folder.iterdir()))
        with session.local_basis(self.folder):
            field._round_solution(self.matrix, self.rhs, None)
            self.assertFalse(list(self.folder.iterdir()))
            first = self.run_unit()
            again = self.run_unit()
            self.assertEqual(self.solve.call_count, 3)
            for left, right in zip(first, again, strict=True):
                np.testing.assert_array_equal(left.view(np.uint64), right.view(np.uint64))
            self.identity["connectivity_sha256"] = "changed"
            self.run_unit()
            with patch.object(projector_mesh, "ROUND_PARTITION_SHA256", "new iron"):
                self.run_unit()
            self.source.return_value = "different solver"
            self.run_unit()
            self.assertEqual(self.solve.call_count, 6)
            self.assertEqual(len(list(self.folder.glob("round-*.npz"))), 4)
        self.run_unit()
        self.assertEqual(self.solve.call_count, 7)

    def test_each_load_must_pass_fresh_residual(self):
        with session.local_basis(self.folder):
            self.run_unit()
            self.rhs[:, -1] *= 2.
            corrected, residuals = self.run_unit()
            self.assertTrue(np.all(residuals < 1.e-7))
            np.testing.assert_allclose(self.matrix @ corrected, self.rhs)
            self.run_unit()
            self.assertEqual(self.solve.call_count, 2)
            self.matrix = self.matrix * .5
            self.solve.side_effect = lambda *args: np.zeros_like(self.rhs)
            with self.assertRaisesRegex(ValueError, "did not converge"):
                self.run_unit()

    def test_corrupt_and_incompatible_packets_are_discarded(self):
        with session.local_basis(self.folder):
            valid, _ = self.run_unit()
            path, = self.folder.glob("round-*.npz")
            for candidate in (valid[:, :-1], valid.astype(np.float32), valid * np.nan):
                session.write_round(path, candidate)
                self.assertIsNone(session.read_round(path, self.rhs.shape))
            np.savez(path, key=path.stem, solution=valid, digest="changed")
            self.assertIsNone(session.read_round(path, self.rhs.shape))
            path.write_bytes(path.read_bytes()[:60])
            actual, _ = self.run_unit()
            self.assertEqual(self.solve.call_count, 2)
            np.testing.assert_array_equal(valid, actual)
            np.testing.assert_array_equal(session.read_round(path, self.rhs.shape), valid)

    def test_failed_session_write_does_not_change_solve(self):
        with session.local_basis(self.folder / "missing"):
            actual, residuals = self.run_unit()
            self.assertTrue(np.all(residuals < 1.e-7))
            np.testing.assert_allclose(self.matrix @ actual, self.rhs)
