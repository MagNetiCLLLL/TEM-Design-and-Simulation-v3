"""Independent control of the two unwindowed pole regions."""
import unittest

import numpy as np

from temsim.fem.dual_gap_check import BASE, CONTROL, DESIGN, contact_check, verify
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.physics.condenser_geometry_study import Pack, mesh_axes, solve_pair_maps


class DualGapTest(unittest.TestCase):
    def test_contact_sensitivity_preserves_coils_and_pole_gaps(self):
        profile = load_profile(default_fem_profile())
        check = contact_check(profile, clearances_um=(0., 50.), pitch=2.)
        ideal, film = [np.asarray(case["cross_fraction_per_drive"]) for case in check["cases"]]
        self.assertTrue(np.all(film > 5*ideal))
        with self.assertRaisesRegex(ValueError, "clearance"):
            contact_check(profile, clearances_um=(-1.,))

    def test_field_selectivity_and_held_out_drive(self):
        # Reuse the normal production mesh. Verify direct joint excitations
        # on a different, cheaper grid here. The report uses a finer grid.
        profile = load_profile(default_fem_profile())
        result, data, z, curves, maps = verify(profile, grids=((.5, 170.), (1., 340.)))
        self.assertEqual(result["status"], "PASS")
        self.assertEqual(set(maps), {BASE, DESIGN, CONTROL})
        self.assertEqual(result["stations_local_mm"], [50., 200.])
        run = result["runs"][0]["results"]
        self.assertGreater(run[BASE]["axial_condition"], 100.)
        self.assertLess(run[DESIGN]["axial_condition"], 2.)
        self.assertLess(abs(run[DESIGN]["axial_cosine"]), .01)
        self.assertGreater(run[CONTROL]["axial_cosine"], .25)
        np.testing.assert_allclose(run[DESIGN]["peak_local_mm"], [50., 200.], atol=.5)
        response = np.array(run[DESIGN]["centre_mT_per_A"])
        np.testing.assert_allclose(curves[DESIGN][:, np.searchsorted(z, [50., 200.])].T, response)
        self.assertTrue((response > 0).all())  # no separate masking of the two steel gaps
        self.assertLess(max(run[DESIGN]["cross_fraction_per_drive"]), .001)
        trial = result["holdout"]
        self.assertEqual(len(trial["residuals"]), 2)
        self.assertGreater(min(trial["cross_fraction"]), 0.)
        np.testing.assert_allclose(trial["direct_centre_mT"], np.eye(2)*10, atol=.05)
        self.assertLess(trial["superposition_max_error_mT"], 1.e-8)
        packs = [Pack(**p) for p in data["packs_mm"]]
        axes = mesh_axes(data["sections_local_zr_mm"], packs, 4., 170.)
        for drives in ([], [[0, np.nan]], [[1]], [[1, 2, 3]]):
            with self.assertRaisesRegex(ValueError, "two finite currents"):
                solve_pair_maps(axes, data["sections_local_zr_mm"][DESIGN], packs,
                                data["relative_permeability"], excitations=drives)
