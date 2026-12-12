import unittest

import numpy as np

from temsim.physics.bore_symmetry import multipole_windows_m, symmetrize


def grid():
    z = np.linspace(0.0, 0.1, 41)
    r = np.linspace(0.0, 0.003, 7)
    a = np.arange(32) * 2 * np.pi / 32
    return z, r, a


def cartesian(br, bt, bz, a):
    out = np.empty(br.shape + (3,))
    out[..., 0] = br * np.cos(a) - bt * np.sin(a)
    out[..., 1] = br * np.sin(a) + bt * np.cos(a)
    out[..., 2] = bz
    return out


class BoreSymmetryTests(unittest.TestCase):
    def test_axisymmetric_lens_field_is_unchanged(self):
        z, r, a = grid()
        Z, R, A = np.meshgrid(z, r, a, indexing="ij")
        bz = np.exp(-((Z - .05) / .01) ** 2)
        br = -0.5 * R * np.gradient(bz, z, axis=0)
        table = cartesian(br, np.zeros_like(br), bz, A)
        np.testing.assert_allclose(symmetrize(z, a, table), table, atol=1e-14)

    def test_dipole_is_removed_and_hexapole_kept_only_in_its_window(self):
        z, r, a = grid()
        Z, R, A = np.meshgrid(z, r, a, indexing="ij")
        dipole = np.zeros(Z.shape + (3,))
        dipole[..., 0] = 1e-4                         # uniform Bx, including on the axis
        hexapole = cartesian(R ** 2 * np.sin(3 * A), R ** 2 * np.cos(3 * A), np.zeros_like(R), A)
        out = symmetrize(z, a, dipole + hexapole, windows=[(0.04, 0.06, 3)])
        inside = (z >= 0.04) & (z <= 0.06)
        np.testing.assert_allclose(out[inside], hexapole[inside], atol=1e-14)
        np.testing.assert_allclose(out[~inside], 0.0, atol=1e-14)
        np.testing.assert_allclose(out[:, 0, :, :2], 0.0, atol=0)

    def test_excited_dipole_channels_are_refused(self):
        sources = {"ac/0/x": dict(kind="saddle", current_A=0.5, coils=[])}
        with self.assertRaises(ValueError):
            multipole_windows_m(sources, 450.0, 20.0)

    def test_multipole_windows_follow_excited_coils(self):
        coils = [dict(center_z_mm=694.5, outer_height_mm=10.0)]
        sources = {"hp": dict(kind="hexapole", current_A=1.0, coils=coils),
                   "off": dict(kind="quadrupole", current_A=0.0, coils=coils),
                   "ac/0/x": dict(kind="saddle", current_A=0.0, coils=[])}
        (lo, hi, order), = multipole_windows_m(sources, 450.0, 20.0)
        self.assertEqual(order, 3)
        self.assertAlmostEqual(lo, (450 + 694.5 - 5 - 20) * 1e-3)
        self.assertAlmostEqual(hi, (450 + 694.5 + 5 + 20) * 1e-3)


if __name__ == "__main__":
    unittest.main()
