"""Analytic controls for signed illumination crossings and matched gun IDs."""

from pathlib import Path
import tempfile
import unittest

import numpy as np

from temsim.editor_batch_gun import digest
from tools.nanoprobe_total_field.check_coil_condenser import matched_exit, paraxial


class CondenserTests(unittest.TestCase):
    def setUp(self):
        self.q = np.array([1., -1., 1j, -1j])*.010
        self.w = np.array([1., 1., 2., 2.])

    def test_immersed_column_with_four_intermediate_crossings(self):
        k = np.pi/10.
        z = np.linspace(0., 45.9, 460)
        # Zero rotating-frame slopes give cos(k z) in a constant field.
        info = paraxial(z, z*0.+k, 44.9, self.q, 1j*k*self.q, self.w)
        for label in ("signed_radial_zeros", "rms_minima"):
            row = info[label]
            self.assertEqual(row["intermediate_count"], 4)
            np.testing.assert_allclose(row["strictly_before_specimen_mm"], [5., 15., 25., 35.])
            np.testing.assert_allclose(row["near_specimen_mm"], [45.])
        self.assertAlmostEqual(info["alpha95_mrad"], 1.e3*np.arctan(k*.010), places=8)

    def test_finite_emittance_waist_is_not_a_ray_zero(self):
        z = np.linspace(0., 13., 261)
        # Displace the chief ray. The azimuthal part keeps the beam finite at z=10.
        info = paraxial(z, z*0., 12., self.q+.023, (-.1+.04j)*self.q+.002j, self.w)
        np.testing.assert_allclose(info["signed_radial_zeros"]["intermediate_mm"], [10.])
        np.testing.assert_allclose(info["rms_minima"]["intermediate_mm"], [.1/(.1**2+.04**2)])

    def test_upstream_terminal_focus_is_reported_not_counted_twice(self):
        z = np.linspace(0., 11.2, 225)
        info = paraxial(z, z*0., 10.2, self.q, -.1*self.q, self.w)
        row = info["signed_radial_zeros"]
        self.assertEqual(row["intermediate_count"], 0)
        np.testing.assert_allclose(row["strictly_before_specimen_mm"], [10.])
        np.testing.assert_allclose(row["near_specimen_mm"], [10.])

    def test_parallel_drift_is_not_a_sequence_of_waists(self):
        z = np.linspace(0., 12., 241)
        info = paraxial(z, z*0., 11., self.q, 0.*self.q, self.w)
        self.assertEqual(info["rms_minima"]["strictly_before_specimen_mm"], [])
        self.assertEqual(info["signed_radial_zeros"]["intermediate_mm"], [])

    def test_replay_brackets_stationary_plane_on_uneven_nodes(self):
        from tools.nanoprobe_total_field.check_coil_condenser import measured_minima

        z = np.array([3., 5., 7., 7.5, 11.])
        rows = measured_minima(z, ((z-7.2)**2+.01)*1.e-12)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["estimated_z_mm"], 7.2)
        self.assertEqual(rows[0]["bracket_mm"], [5., 7.5])
        self.assertEqual(measured_minima(z, (z-11.)**2), [])
        with self.assertRaisesRegex(ValueError, "envelope"):
            measured_minima(z, z*np.nan)

    def test_census_rejects_wrong_exit_order_or_part_digest(self):
        ids, exits = np.arange(4), np.array([True, True, False, True])
        arrived = np.array([True, False, False, True])
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp)
            file = folder/"gun-0000000.npz"
            np.savez(file, ray_id=ids, alive=exits, weight=self.w, x_m=ids,
                     y_m=ids, tx_rad=ids, ty_rad=ids, energy_offset_ev=ids)
            manifest = dict(parts=[(file.name, digest(file), 3, 4)], width=4, exits=3)
            phase = matched_exit(folder, manifest, ids, self.w, exits, arrived)
            np.testing.assert_array_equal(phase[:, 0], [0, 3])
            with self.assertRaisesRegex(ValueError, "IDs"):
                matched_exit(folder, manifest, ids[::-1], self.w, exits, arrived)
            file.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "digest"):
                matched_exit(folder, manifest, ids, self.w, exits, arrived)
