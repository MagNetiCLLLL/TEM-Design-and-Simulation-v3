"""Numerical checks for coupled 3D magnetic fields and finite-particle readout."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.sparse import csr_matrix
from threadpoolctl import threadpool_limits

from temsim.fem import eels_layers, eels_mesh
from temsim.fem import eels_volume as volume
from temsim.fem.eels import acquire
from temsim.fem.eels_joint import paired_drives
from temsim.fem.eels_sensor import _zero
from temsim.fem.eels_trace3d import JointFilter
from temsim.fem.eels_transport import layout


class VolumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta, cls.data = volume.solve(1.0, experimental_mesh=True)
        cls.filter = JointFilter(cls.meta, cls.data, 300000.5510803412)

    def test_global_equilibrium_and_coil_reciprocity(self):
        # Reassemble from geometry and apply stiffness to all solution columns.
        d = self.data
        s, ends, radius = volume._longitudinal(2.0)
        with threadpool_limits(limits=volume.PROFILE_THREADS, user_api="blas"):
            free, diag, adj, rhs = eels_layers.assemble(d["points"], d["triangles"], s, ends, radius, 11)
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

    def test_transverse_mirror_is_mesh_only(self):
        d = self.data
        coordinates = {tuple(point) for point in d["points"]}
        self.assertTrue(all((-x, y) in coordinates for x, y in coordinates))
        # Retain the tapered sector field index, whilst suppressing the
        # spurious integral of a quadrupole far from the sector.
        b = d["coefficients"]
        self.assertGreater(np.max(abs(b[:, 1, 0])), 1.0e-6)
        self.assertLess(abs(np.trapezoid(b[:, 0, 10], d["s"])), 1.0e-8)

    def test_exact_condensation_including_linear_end_turn(self):
        k = np.array([[5.0, -2.0], [-2.0, 3.0]])
        m = np.array([[2.0, 0.5], [0.5, 1.0]])
        source = np.array([[1.0, 0.3], [-0.9, 1.5]])
        for depth in (0, 1, 4):
            n = 2**depth
            h = 3.0 / n
            a, b, u, v = eels_layers.Layers(csr_matrix(k), csr_matrix(m), source, depth).slab(3.0)
            cells = np.zeros((2 * n + 2, 2 * n + 2))
            rhs = np.zeros((len(cells), 2))
            load = np.linspace(0.3, 1.0, n + 1)
            mass = np.array([[2.0, 1.0], [1.0, 2.0]]) * h / 6.0
            for j in range(n):
                span = slice(2 * j, 2 * j + 4)
                cells[span, span] += np.kron(mass, k) + np.kron(np.array([[1.0, -1.0], [-1.0, 1.0]]) / h, m)
                rhs[span] += np.kron((mass @ load[j : j + 2])[:, None], source)
            face = [0, 1, -2, -1]
            interior = slice(2, -2)
            couple = cells[face, interior]
            op = cells[np.ix_(face, face)] - couple @ np.linalg.solve(cells[interior, interior], couple.T)
            f = rhs[face] - couple @ np.linalg.solve(cells[interior, interior], rhs[interior])
            np.testing.assert_allclose(op, np.block([[a, b], [b, a]]), atol=2.0e-12)
            np.testing.assert_allclose(f, np.vstack((0.3 * u + v, u + 0.3 * v)), atol=2.0e-12)

    def test_blades_reject_identity_independent_pencils(self):
        f = self.filter
        state = np.zeros((6, 4))
        loss = np.array([0.0, 16.7, 33.0, 0.0, 16.7, 10.0])
        r, a = acquire(f, state, f.energy_ev - loss, slit_ev=3.2, centre_ev=16.7)
        np.testing.assert_array_equal(a["pixel"] >= 0, loss == 16.7)
        self.assertEqual(r["events"]["slit"], 4)
        self.assertGreater(r["slit_gap_um"], 10.0)

    def test_frozen_currents_and_blades_after_axial_refinement(self):
        with (
            patch.object(volume, "Delaunay", side_effect=AssertionError("dynamic triangulation")),
            patch.object(volume, "_longitudinal", side_effect=AssertionError("dynamic slicing")),
        ):
            info, volume_data = volume.solve()
        self.assertTrue(eels_mesh.is_fixed(info))
        self.assertEqual(info["subdivisions"], 2 * self.meta["subdivisions"])
        # Do not align the second field, move a blade, or calibrate its axis.
        with patch(
            "temsim.fem.eels_trace3d.LinearNDInterpolator", side_effect=AssertionError("outer remesh")
        ):
            ref = JointFilter(info, volume_data, self.filter.energy_ev, 1600.0)
        coarse = JointFilter(self.meta, self.data, ref.energy_ev, 1600.0, drives=ref.drives.copy())
        states = np.zeros((4, 4))
        energy = ref.energy_ev - np.array([0.0, 0.75, 1.0, 3.0])
        p = [f.trace(states, energy, blade=[-0.08, 0.08])[0] for f in (ref, coarse)]
        np.testing.assert_array_equal(coarse.drives, ref.drives)
        for trace in p:
            np.testing.assert_equal(trace[:, 0], np.zeros(4))
            self.assertGreater(trace[1, 4] - trace[0, 4], 1.1)
        self.assertLess(max(abs(p[0][:, 4] - p[1][:, 4])) / ref.geometry.pitch_mm, 0.1)
        # Both new operating settings use the exact same 31 solved drive bases.
        zoom = JointFilter(info, volume_data, ref.energy_ev, 4800.0)
        stats, hit = acquire(zoom, states, ref.energy_ev - np.array([0.0, 0.5, 1.0, 16.7]), guard_gap_mm=0.05)
        self.assertAlmostEqual(stats["dispersion_um_ev"], 4800.0, delta=20.0)
        self.assertEqual(stats["detected"], 3)
        self.assertGreater(hit["pixel"][1] - hit["pixel"][0], 165)
        self.assertEqual(hit["pixel"][-1], -1)
        selected = JointFilter(info, volume_data, ref.energy_ev, 480.0)
        self.assertAlmostEqual(np.diff(selected.slit_positions_um)[0], -2.50, delta=0.02)
        _, a = acquire(
            selected, states, ref.energy_ev - np.array([15.1, 16.7, 18.3, 17.9]), centre_ev=16.7, slit_ev=3.2
        )
        np.testing.assert_array_equal(a["pixel"] >= 0, [False, True, False, True])
        self._check_native_focus(info, volume_data, ref.energy_ev, states)
        self._check_blade_trim(selected, states)
        self._check_matched_settings(info, volume_data, ref.energy_ev)

    def _check_matched_settings(self, meta, data, energy):
        from temsim.fem.eels_stable import BAND_TRIM_UM, GUARD_UM, HIGH_GAIN

        band = JointFilter(meta, data, energy, 480, stable_focus=True)
        self.assertAlmostEqual(np.diff(band.slit_positions_um)[0], -2.5, delta=0.02)
        r, a = acquire(
            band,
            np.zeros((4, 4)),
            energy - np.array([0.0, 15.1, 16.7, 18.3]),
            centre_ev=16.7,
            slit_ev=3.2,
            blade_trim_um=BAND_TRIM_UM,
        )
        self.assertAlmostEqual(r["dispersion_um_ev"], 480, delta=0.25)
        np.testing.assert_array_equal(a["pixel"] >= 0, [False, False, True, False])
        high = JointFilter(meta, data, energy, HIGH_GAIN, stable_focus=True)
        loss = np.array([-0.7, 0.0, 0.5, 0.85, 16.7])
        r, a = acquire(high, np.zeros((5, 4)), energy - loss, guard_gap_mm=GUARD_UM / 1000)
        self.assertAlmostEqual(r["dispersion_um_ev"], HIGH_GAIN, delta=0.25)
        np.testing.assert_array_equal(a["pixel"] >= 0, [True, True, True, True, False])
        np.testing.assert_allclose(a["loss_axis_ev"][a["pixel"][:4]], loss[:4], atol=0.0007)
        with self.assertRaises(ValueError):
            JointFilter(meta, data, energy, HIGH_GAIN, stable_focus=True, drives=high.drives + 0.001)
        with self.assertRaises(ValueError):
            JointFilter(meta, data, energy, HIGH_GAIN, stable_focus=True, step=1.0)
        with self.assertRaises(ValueError):
            JointFilter(self.meta, self.data, energy, 480, stable_focus=True)

    def _check_native_focus(self, meta, data, energy, states):
        beam = JointFilter(meta, data, energy, 12000)
        self.assertAlmostEqual(beam.measured[-1], -0.95, places=3)
        self.assertAlmostEqual(beam.test_loss_ev, 0.50)
        loss = np.array([-1.0, 0.0, 0.5, 1.0])
        stats, hits = acquire(beam, states, energy - loss, guard_gap_mm=0.022)
        self.assertEqual(stats["detected"], 4)
        self.assertAlmostEqual(stats["dispersion_um_ev"], 12000.0, delta=0.25)
        self.assertGreater(hits["pixel"][2] - hits["pixel"][1], 420)
        self.assertTrue(np.all(hits["calibrated"]))
        np.testing.assert_allclose(hits["loss_axis_ev"][hits["pixel"]], loss, atol=0.0007)
        with self.assertRaises(ValueError):
            JointFilter(meta, data, energy, 12000, drives=beam.drives + 0.01)
        with self.assertRaises(ValueError):
            JointFilter(meta, data, energy + 0.01, 12000)
        with self.assertRaises(ValueError):
            JointFilter(self.meta, self.data, energy, 12000)
        with self.assertRaises(ValueError):
            JointFilter(meta, data, energy, 12000, corrected=False)

    def _check_blade_trim(self, beam, states):
        energy = beam.energy_ev - np.array([15.35, 16.7, 18.06, 18.11])
        window = dict(slit_ev=3.2, centre_ev=16.7)
        old, a = acquire(beam, states, energy, **window)
        trim = [-0.26, -0.19]
        new, b = acquire(beam, states, energy, blade_trim_um=trim, **window)
        np.testing.assert_array_equal(a["pixel"] >= 0, [True, True, False, False])
        np.testing.assert_array_equal(b["pixel"] >= 0, [False, True, True, False])
        self.assertNotIn("blade_trim_um", old)
        self.assertEqual(new["blade_trim_um"], trim)
        self.assertEqual(new["slit_ev"], old["slit_ev"])
        self.assertEqual(new["centre_ev"], old["centre_ev"])
        self.assertAlmostEqual(new["slit_centre_mm"], old["slit_centre_mm"] - 0.000225)
        self.assertAlmostEqual(new["slit_gap_um"], old["slit_gap_um"] + 0.07)
        np.testing.assert_array_equal(a["loss_axis_ev"], b["loss_axis_ev"])
        with self.assertRaises(ValueError):
            acquire(beam, states, energy, blade_trim_um=trim)
        for bad in ([1, -1], [2, 0], [np.nan, 0], [0]):
            with self.assertRaises(ValueError):
                acquire(beam, states, energy, blade_trim_um=bad, centre_ev=0, slit_ev=0.1)

    def test_paired_survey_profile_is_frozen_and_bound_to_column(self):
        energy = self.filter.energy_ev
        drives = paired_drives(self.meta, energy)
        with self.assertRaises(ValueError):
            paired_drives(self.meta, energy + 0.01)
        with self.assertRaises(ValueError):
            paired_drives(dict(self.meta, inputs_sha256="stale"), energy)
        beam = JointFilter(self.meta, self.data, energy, 480.0, drives=drives.copy())
        np.testing.assert_array_equal(beam.drives, drives)
        trace, _ = beam.trace(np.zeros((3, 4)), energy - np.array([0.0, 0.75, 16.7]), blade=[-0.2, 0.2])
        np.testing.assert_array_equal(trace[:, 0], np.zeros(3))
        self.assertLess(abs(trace[0, 4]), beam.geometry.pitch_mm / 10)
        self.assertAlmostEqual(trace[1, 4] - trace[0, 4], 0.36, delta=0.005)
        currents = paired_drives(self.meta, energy, 1600.0)
        zoom = JointFilter(self.meta, self.data, energy, 1600.0, drives=currents.copy())
        losses = np.array([0.0, 0.75])
        # The local dispersion near zero is a derivative. At 0.75 eV the
        # finite shift must be measured on the nonlinear calibration curve.
        report, hits = acquire(zoom, np.zeros((2, 4)), energy - losses, guard_gap_mm=0.16)
        self.assertEqual(report["detected"], 2)
        self.assertAlmostEqual(report["dispersion_um_ev"], 1600.0, delta=2.0)
        np.testing.assert_allclose(hits["loss_axis_ev"][hits["pixel"]], losses, atol=0.005)
        np.testing.assert_array_equal(zoom.drives, currents)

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

    def test_doublet_needs_two_calibrated_maxima(self):
        from tools.nanoprobe_total_field.eels_doublet import supported

        axis = np.linspace(-1.4, 1.4, 2001)
        exposure = ({"sensor": {"peak_ev": 0.334}}, {"loss_axis_ev": axis, "calibrated": abs(axis) <= 1.16})
        self.assertTrue(supported(exposure, 0.50))
        self.assertTrue(supported(exposure, 0.75))
        self.assertFalse(supported(exposure, 1.00))
