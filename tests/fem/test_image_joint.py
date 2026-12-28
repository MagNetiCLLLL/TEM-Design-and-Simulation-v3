"""Checks on the common projection-insert magnetic problem."""
import unittest

import numpy as np
from scipy.integrate import trapezoid

from temsim.fem.image_joint import HP, NAMES, PERIOD, grid, harmonic, sector, solve_joint
from temsim.fem.image_hex_fem import design


class JointImageMagnetTest(unittest.TestCase):
    def test_shield_replaces_air_on_the_same_grid(self):
        before, after = [grid(.5, 600., .105, enabled, .5) for enabled in (False, True)]
        for key in ("r", "theta", "z", "region"):
            np.testing.assert_array_equal(getattr(before,key), getattr(after,key))
        change = before.mu != after.mu
        self.assertTrue(change.any())
        self.assertTrue(np.all(before.mu[change] == 1.))
        self.assertTrue(np.all(after.mu[change] == 8000.))

    def test_periodic_modal_transforms_retain_all_modes(self):
        d = design()
        mesh = grid(.5, 600., .08, True, .5)
        for anti in (False, True):
            for region in (None, *HP):
                values, v, inv, source = sector(mesh.theta,d,mesh.centres,region,anti)
                np.testing.assert_allclose(inv @ v, np.eye(len(values)), atol=1.e-10)
                self.assertEqual(np.count_nonzero(values == 0.), int(not anti))
                if not anti and region is None:
                    np.testing.assert_allclose(source[0,-2:],0.,atol=1.e-11)
                    np.testing.assert_allclose(source[1:,0],0.,atol=1.e-11)

    def test_clocking_convention(self):
        theta = np.linspace(0.,PERIOD,101)
        phase = .107
        for m in (3,6):
            trace = np.sin(m*(theta[:-1]-phase))
            self.assertAlmostEqual(abs(harmonic(theta,trace,m)-np.exp(1j*m*phase)), 0., places=6)

    def test_trim_pairs_have_independent_quadratures(self):
        basis, info = solve_joint(.12678343,scale=.4,padding=500.,auxiliary=True,dense_fringe=True)
        self.assertEqual(len(basis["names"]),13)
        g3 = trapezoid(basis["g3_T_mm2_A"],basis["z_mm"],axis=0)
        for k in (9,11):
            self.assertGreater(abs(g3[k]),1.e-4)
            self.assertAlmostEqual(np.angle(g3[k+1]/g3[k]),np.pi/2.,delta=.06)
        np.testing.assert_allclose(info["direct_specimen_Bz_T_per_A"][-4:],0.,atol=1.e-12)

    def test_combined_bore_and_residual(self):
        phi = .105
        basis, info = solve_joint(phi, scale=.4, padding=500., dense_fringe=True)
        self.assertEqual(tuple(basis["names"]), NAMES)
        self.assertEqual(info["unknowns"],info["anti"]["unknowns"]+info["periodic"]["unknowns"])
        self.assertLess(max(info["periodic"]["relative_residual"]), 1.e-7)
        z = basis["z_mm"]
        bz = basis["bz_T_A"]
        self.assertTrue(np.all((.03 < bz[:,:5].max(axis=0)) & (bz[:,:5].max(axis=0) < .07)))
        self.assertLess(abs(bz[:,5:]).max(), 1.e-10)
        g3 = trapezoid(basis["g3_T_mm2_A"], z, axis=0)
        g6 = trapezoid(basis["g6_T_mm5_A"], z, axis=0)
        self.assertAlmostEqual(np.angle(g3[6]/g3[5]), 3.*phi, delta=.015)
        self.assertAlmostEqual(np.angle(g6[8]/g6[7]), np.pi/2., delta=.06)
        self.assertTrue(.04 < abs(g3[5]) < .09)
        self.assertTrue(1.e-4 < abs(g6[7]) < 5.e-4)
        # A sparse upstream air interval can create a false shoulder in G6.
        # The adjacent ADL yoke is far from this compact sixfold field.
        from temsim.fem.image_column import JOINT_CENTRES
        near = abs(z-JOINT_CENTRES["DP"])<=20.
        dp = basis["g6_T_mm5_A"][near,7]
        self.assertLess(abs(dp-dp[::-1]).max()/abs(dp).max(),1.e-4)


if __name__ == "__main__":
    unittest.main()
