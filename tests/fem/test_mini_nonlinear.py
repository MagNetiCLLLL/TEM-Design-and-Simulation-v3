"""Coupled field trials preserve the selected instrument and its working gaps."""
from copy import deepcopy
import unittest

import numpy as np

from temsim.fem.mini_nonlinear import MiniObjective
from temsim.fem.profiles import default_fem_profile, load_profile


class MiniCircuitTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())
        cls.table = dict(z_m=np.arange(1470., 1601., .5)*.001, radii_m=np.arange(0., 2.9, .24)*.001)
        cls.design = MiniObjective(cls.profile, redesign=True, pitch_mm=3.)

    def test_variant_keeps_the_working_planes_and_material_curve(self):
        original = deepcopy(self.profile)
        ref = MiniObjective(self.profile, pitch_mm=3.)
        self.assertEqual([p.turns for p in ref.packs], [17, 580, 580])
        self.assertEqual([p.turns for p in self.design.packs], [216, 580, 580])
        self.assertEqual(ref.windows, self.design.windows)
        self.assertEqual(ref.recipe["bh_sha256"], self.design.recipe["bh_sha256"])
        self.assertEqual(set(self.design.recipe["bh_sha256"]), {"armco_pure_iron"})
        self.assertGreater(min(self.design.recipe["clearances_mm"].values()), 0.)
        self.assertEqual(self.profile, original)

    def test_field_uses_joint_excitation_and_only_fills_empty_windows(self):
        field = self.design.solve(self.table, 72.5, -11.714)
        self.assertLess(field.metadata["relative_residual"], 1.e-7)
        self.assertLessEqual(field.metadata["peak_iron_t"], self.design.materials[0]["b_t"][-1])
        self.assertGreater(field.metadata["peaks"]["Mini"]["bz_t"], .4)
        self.assertLess(field.metadata["peaks"]["OL"]["bz_t"], -.4)
        self.assertAlmostEqual(field.metadata["mini_gross_a_mm2"], 72.5)
        self.assertFalse(np.any(field.bz_t[~field.support]))
        values = np.zeros((*field.bz_t.shape, 8, 3))
        values[0] = .007
        old = dict(self.table, field_sha=np.array("unpowered"), polar_field_T=values)
        updated = field.apply(old)
        v = updated["polar_field_T"]
        np.testing.assert_array_equal(v[~field.support], values[~field.support])
        np.testing.assert_allclose(v[field.support, :, 0, 2], field.bz_t[field.support])
        np.testing.assert_allclose(v[:, :, 4, 0], np.where(field.support[:, None], -v[:, :, 0, 0], v[:, :, 0, 0]))
        self.assertFalse(np.any(values[field.support]))
        self.assertNotEqual(str(updated["field_sha"]), str(old["field_sha"]))
        with self.assertRaisesRegex(ValueError, "Remove"):
            field.apply(updated)
        with self.assertRaisesRegex(ValueError, "grid"):
            field.apply(dict(old, z_m=old["z_m"]+.001))

    def test_reject_unverified_inputs(self):
        for current in [np.inf, True, float("nan")]:
            with self.assertRaises(ValueError):
                self.design.solve(self.table, current, 0.)
        with self.assertRaisesRegex(ValueError, "grid"):
            self.design.solve(dict(self.table, radii_m=np.array([0., .003])), 1., 1.)
        with self.assertRaises(ValueError):
            MiniObjective(self.profile, pitch_mm=-1.)
        bad = deepcopy(self.profile)
        bad["constitutive_curves"]["armco_pure_iron"]["sha256"] = "0"*64
        with self.assertRaises(ValueError):
            MiniObjective(bad)
