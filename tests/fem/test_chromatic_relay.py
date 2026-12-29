"""Optical and numerical checks for the downstream-only imaging trim."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import image_column as ic, projector as pj, post_objective as trim
from temsim.fem.profiles import load_profile,default_fem_profile
from temsim.paths import project_root
from tools.nanoprobe_total_field.image_chromatic_audit import energy_measure
from tools.nanoprobe_total_field.image_chromatic_mesh import modal_check


class ChromaticRelayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())
        root = project_root()/"configs/physics"
        cls.previous = load_profile(root/"normal_projector_band.json")
        cls.current = load_profile(root/"normal_projector_chromatic.json")
        cls.co = cls.current["branches"][0]["post_axis_T"]

    def test_design_switch_only_changes_the_imaging_relay(self):
        for key in ("schema","voltage_V","objective_A"):
            self.assertEqual(self.current[key],self.previous[key])
        self.assertEqual(self.current["branches"][1:],self.previous["branches"][1:])
        self.assertEqual(self.current["branches"][0]["reference_energy_eV"],
                         self.previous["branches"][0]["reference_energy_eV"])
        with patch("temsim.fem.normal_default.matches_relay",return_value=True):
            args = self.profile,dict(illumination=dict(geometry="split_return")),"imaging","camera"
            for old,cfg in ((True,self.previous),(False,self.current)):
                found = pj._normal_settings(*args,1.e5,trim.CURRENT_A,300000.,prior_band=old,prior_chromatic=not old)
                self.assertEqual(found[1],cfg["branches"][0])
            with self.assertRaisesRegex(ValueError,"historical"):
                pj.solve_projector(*args,prior_band=True,prior_joint=True)

    def test_chromatic_change_has_zero_support_upstream_and_in_projectors(self):
        g = ic.geometry(self.profile,"camera",shield=True,auxiliary=True)
        raw = pj.projector_field(self.profile,g.detector_z_mm-ic.SHIFT)
        old = ic.extend(raw,g,trim.CURRENT_A)
        new = ic.extend(raw,g,trim.CURRENT_A,coefficients=self.co)
        q = new.z_mm-new.z_mm[0]
        outside = (q<=0.) | (q>=trim.LENGTH_MM)
        self.assertTrue(np.array_equal(old.bz_t_per_a_r[outside],new.bz_t_per_a_r[outside]))
        self.assertTrue(np.array_equal(old.bz_t_per_a_r[:,:,1:],new.bz_t_per_a_r[:,:,1:]))
        self.assertLess(new.meta["post_objective"]["peak_axis_trim_T"],1.5)
        self.assertGreater(new.meta["post_objective"]["peak_axis_trim_T"],1.)
        with self.assertRaisesRegex(ValueError,"harmonics"):
            trim.apply_trim(raw,trim.CURRENT_A,coefficients=self.co[:-1])

    def test_prescribed_ol_harmonics_converge_on_an_independent_grid(self):
        rough,fine = [modal_check(self.co,n,4*n)["sampled_peak_error_T"] for n in (72,288)]
        self.assertLess(fine,.0001)
        self.assertLess(fine,rough/10.)

    def test_current_partition_preserves_first_moment_and_rejects_missing_groups(self):
        e = 300000.+np.linspace(0,4,4096)
        w = np.linspace(.4,1.4,len(e))**2
        u,m = energy_measure(dict(energy_eV=e,current_uA=w))
        self.assertEqual(len(m),128)
        self.assertAlmostEqual(m.sum(),1.)
        self.assertAlmostEqual(u@m,np.average(e,weights=w),places=8)
        with self.assertRaisesRegex(ValueError,"128"):
            energy_measure(dict(energy_eV=e*0.+300000.,current_uA=w))
