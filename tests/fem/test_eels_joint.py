"""Numerical checks for coupled 3D magnetic fields and finite-particle readout."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from temsim.fem import eels_volume as volume
from temsim.fem.eels import acquire
from temsim.fem.eels_sensor import _zero
from temsim.fem.eels_trace3d import JointFilter
from temsim.fem.eels_transport import layout


class VolumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.data = volume.solve(1.0, threads=2)
        cls.filter = JointFilter(cls.meta, cls.data, 300000.5510803412)

    def test_global_equilibrium_and_coil_reciprocity(self):
        # Reassemble from geometry and apply stiffness to all solution columns.
        d = self.data
        s, ends, radius = volume._longitudinal(1.0)
        free, diag, adj, rhs = volume._assemble(d["points"], d["triangles"], s, ends, radius)
        np.testing.assert_array_equal(d["free"], free)
        potential = d["potential"]
        self.assertEqual(potential.shape, rhs.shape)
        self.assertEqual(rhs.shape[-1], 31)
        self.assertLess(self.meta["residual"], 1.0e-8)
        applied = np.stack([matrix @ block for matrix, block in zip(diag, potential)])
        for j, coupling in enumerate(adj):
            applied[j] += coupling @ potential[j + 1]
            applied[j + 1] += coupling.T @ potential[j]
        self.assertLess(np.linalg.norm(applied - rhs) / np.linalg.norm(rhs), 1.0e-9)
        mutual = np.einsum("ijk,ijl->kl", rhs, potential)
        np.testing.assert_allclose(mutual, mutual.T, rtol=5.0e-8, atol=1.0e-7)
        self.assertGreater(abs(mutual[0, 13]), 0.01)
        # In the upstream adapter the winding loads vanish but leakage persists.
        self.assertFalse(rhs[s < 0.0].any())
        self.assertGreater(np.max(abs(d["coefficients"][s < 0.0, 0, 0])), 1.0e-9)

    def test_actual_fringe_and_calibrated_detector(self):
        f = self.filter
        z = f.geometry.s
        knots = self.data["s"]
        knots = knots[(knots > z[0]) & (knots < z[-1])]
        self.assertLess(max(np.min(abs(z - s)) for s in knots), 1e-8)
        original = layout()
        for flag in (11, 12):
            np.testing.assert_allclose(
                z[1:][f.geometry.steps[:, flag] > 0], original.s[1:][original.steps[:, flag] > 0]
            )
        self.assertLess(z[0], 0.0)
        self.assertAlmostEqual(z[-1], layout().s[-1])
        self.assertGreater(np.max(abs(f.field[::2, 6])), 1.0e-6)
        sample = np.zeros((4, 4))
        sample[-1, 0] = 3.0
        r, p = acquire(f, sample, f.energy_ev - np.array([0.0, 1.0, 16.7, 0.0]), keep=4)
        self.assertEqual(r["events"]["entrance"], 1)
        self.assertEqual(r["detected"], 3)
        self.assertEqual(p["pixel"][-1], -1)
        self.assertTrue(np.isnan(p["xy_mm"][-1, -1]).all())
        self.assertTrue(np.all(np.diff(p["pixel"][:3]) > 10))
        self.assertAlmostEqual(r["dispersion_um_ev"], 240.0, delta=1.0)
        np.testing.assert_allclose(p["loss_axis_ev"][p["pixel"][:3]], [0.0, 1.0, 16.7], atol=0.04)
        self.assertEqual(p["counts"].sum(), 3)

    def test_blades_reject_identity_independent_pencils(self):
        f = self.filter
        state = np.zeros((6, 4))
        loss = np.array([0.0, 16.7, 33.0, 0.0, 16.7, 10.0])
        r, a = acquire(f, state, f.energy_ev - loss, slit_ev=3.2, centre_ev=16.7)
        np.testing.assert_array_equal(a["pixel"] >= 0, loss == 16.7)
        self.assertEqual(r["events"]["slit"], 4)
        self.assertGreater(r["slit_gap_um"], 10.0)

    def test_changed_field_rejected(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "bad.npz"
            np.savez(path, metadata=json.dumps(dict(self.meta, digest="bad")), s=self.data["s"])
            with self.assertRaisesRegex(ValueError, "archive"):
                volume.read(path)

    def test_physical_guard_clips_outlying_beam_before_relay(self):
        f = self.filter
        energies = f.energy_ev - np.array([0.0, 1.0, 16.7])
        r, a = acquire(f, np.zeros((3, 4)), energies, guard_gap_mm=0.08)
        self.assertEqual(r["events"]["slit"], 1)
        self.assertEqual(r["slit_gap_um"], 80.0)
        np.testing.assert_array_equal(a["pixel"] >= 0, [True, True, False])
        self.assertTrue(np.isnan(a["detector_x_mm"][-1]))

    def test_zero_loss_tracks_dominant_peak(self):
        peaks = [
            dict(loss_ev=0.0, height=10.0),
            dict(loss_ev=0.26, height=1000.0),
            dict(loss_ev=16.0, height=1.0e5),
        ]
        self.assertEqual(_zero(np.arange(-5.0, 20.0, 0.03), peaks, {}), peaks[1])
