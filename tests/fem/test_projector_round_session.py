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

    def test_preview_handoff_scoped_to_geometry_design_and_profile(self):
        from types import SimpleNamespace
        from temsim.fem.profiles import default_fem_profile, load_profile

        profile = load_profile(default_fem_profile())
        geometry = SimpleNamespace(sample_z_mm=1599.2, detector_z_mm=3314.15)
        spec = dict(hex_sha256="hex", round_sha256="round", rotation_rad={"HP2": .12678343})

        def key(step=.05):
            return session.preview_bore_file(profile, geometry, step, spec)

        self.assertIsNone(key())
        with session.local_basis(self.folder):
            current = key()
            self.assertIsNotNone(current)
            self.assertNotEqual(current, key(.025))
            geometry.detector_z_mm += 1.
            self.assertNotEqual(current, key())
            geometry.detector_z_mm -= 1.
            spec["hex_sha256"] = "changed"
            self.assertNotEqual(current, key())
            spec["hex_sha256"] = "hex"
            with patch.object(projector_mesh, "ROUND_PARTITION_SHA256", "different"):
                self.assertNotEqual(current, key())
            profile["solution_sha256"] = "other"
            self.assertIsNone(key())

    def test_preview_reuses_geometry_only_within_its_own_solve(self):
        from temsim.fem import image_column
        from temsim.fem.profiles import default_fem_profile, load_profile

        profile = load_profile(default_fem_profile())
        direct = field._extract(profile)
        basis = {}
        image_column.geometry(profile, "flu_screen", _live_basis=basis)
        with patch.object(field, "read_document", side_effect=AssertionError):
            captured = field._extract(profile, _verified=basis["geometry_inputs"])
        self.assertEqual(captured[0], direct[0])
        np.testing.assert_array_equal(captured[1], direct[1])
        self.assertEqual(captured[2:], direct[2:])
        with patch.object(field, "validate_active_fem_profile", side_effect=ValueError):
            with self.assertRaises(ValueError):
                field._extract(profile)

    def test_preview_requires_matching_round_bore_insert_and_all_residuals(self):
        from hashlib import sha256
        from temsim.fem.profiles import default_fem_profile, load_profile

        profile = load_profile(default_fem_profile())
        lock = projector_mesh.load()
        geometry = field._extract(profile)
        mesh = projector_mesh._identity(lock["round"])
        mesh["relative_residuals"] = [1.e-12]*5
        bore = np.arange(60.).reshape(4, 3, 5)
        axis = bore[:, 0].copy()
        meta = dict(mesh=mesh, solution_sha256=profile["solution_sha256"],
                    section_sha256=mesh["section_sha256"], basis_sha256=sha256(axis).hexdigest(),
                    radial_basis_sha256=sha256(bore).hexdigest())
        blank = field.ProjectorField(np.arange(4.), tuple(field.LENSES), axis, geometry[1],
                                     meta, np.arange(3.), bore)
        info = dict(local_sha256="local", bore_sha256="joint")
        path = self.folder / "round-bore-preview.npz"
        self.enterContext(session.local_basis(self.folder))
        self.enterContext(patch.object(field, "_extract", return_value=geometry))
        self.enterContext(patch("temsim.fem.profiles.input_file"))
        joint = self.enterContext(patch.object(session, "read_basis", return_value=({}, info, {})))

        def read():
            return session.read_preview_bore(path, profile)

        self.assertIsNone(read())
        session.write_preview_bore(path, blank, info)
        actual, insert = read()
        np.testing.assert_array_equal(actual.bz_t_per_a_r.view(np.uint64), bore.view(np.uint64))
        np.testing.assert_array_equal(actual.bz_t_per_a, axis)
        self.assertEqual(insert[1], info)
        other = path.with_name("other.npz")
        other.write_bytes(path.read_bytes())
        self.assertIsNone(session.read_preview_bore(other, profile))
        joint.return_value = ({}, dict(info, local_sha256="stale"), {})
        self.assertIsNone(read())
        joint.return_value = ({}, info, {})
        self.assertIsNotNone(read())
        mesh["relative_residuals"][-1] = 1.e-7
        session.write_preview_bore(path, blank, info)
        self.assertIsNone(read())
        mesh["relative_residuals"][-1] = 1.e-12
        bore[-1, -1, -1] += 1.
        session.write_preview_bore(path, blank, info)
        self.assertIsNone(read())
        path.write_bytes(path.read_bytes()[:80])
        self.assertIsNone(read())
