"""Installation, source separation and optical checks for the wound OL."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import image_cartridge as mc, image_column as ic, projector as pj
from temsim.fem.profiles import load_profile, default_fem_profile
from temsim.paths import project_root
from tools.nanoprobe_total_field.image_corrector_fit import rays


class CartridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile=load_profile(default_fem_profile())
        cls.config=load_profile(project_root()/"configs/physics/normal_projector_cartridge.json")

    def test_bobbins_clear_the_liner_and_each_other(self):
        h=mc.hardware()
        self.assertEqual(tuple(h["packs"]),mc.COILS)
        self.assertEqual(len(h["packs"]),42)
        self.assertEqual(len(h["iron"]),8)
        self.assertGreater(h["start_mm"],0.)
        self.assertLess(h["outer_mm"],2.5)
        boxes=[]
        for p in h["packs"].values():
            self.assertGreater(p["turns"],0)
            boxes.append((p["start"],p["stop"],p["inner"],p["outer"]))
        for p in h["iron"].values():
            z,r=np.array(p["zr_mm"]).T
            boxes.append((z.min(),z.max(),r.min(),r.max()))
        for j,(a,b,r,R) in enumerate(boxes):
            self.assertTrue(h["start_mm"]<=a<b<=h["stop_mm"])
            self.assertTrue(h["inner_mm"]<r<R<=h["outer_mm"])
            for c,d,s,S in boxes[:j]:
                self.assertFalse(min(b,d)>max(a,c) and min(R,S)>max(s,r))
        for entry in self.config["branches"]:
            self.assertEqual(set(entry["cartridge_A"]),set(mc.COILS))
            self.assertNotIn("post_axis_T",entry)
            self.assertTrue(all(np.isfinite(v) for v in entry["cartridge_A"].values()))
            self.assertEqual(entry["cartridge_A"],self.config["branches"][0]["cartridge_A"])
            self.assertEqual(entry["reference_energy_eV"],self.config["branches"][0]["reference_energy_eV"])

    def test_incompatible_excitation(self):
        im=self.config["branches"][0]
        with self.assertRaisesRegex(ValueError,"prescribed"):
            ic.assemble(None,None,None,dict(im,post_axis_T=[0.]*13))
        with self.assertRaisesRegex(ValueError,"historical"):
            pj.solve_projector(self.profile,{},"imaging","camera",prior_chromatic=True,prior_band=True)

    def test_vacuum_polynomial_survives_global_flux_interpolation(self):
        from types import SimpleNamespace
        from scipy.interpolate import CubicSpline
        from temsim.fem.projector_transport import _flux_coefficients
        r=np.arange(41)*.25
        z=np.linspace(-1.,2.,7)
        base=SimpleNamespace(z_mm=mc.CENTRE+z[2:],radii_mm=r)
        s=r[:4]**2
        raw=(1+z[:,None])*(2.-3.*s+5.*s**2-9.*s**3)
        data=dict(offset_mm=z,main=raw,bare=np.zeros_like(raw),coils=raw[:,:,None])
        _,tube=mc.profiles(base,1.,data)
        samples=np.zeros((len(base.z_mm),len(r)))
        samples[:,:13]=tube[:,:,0]
        inner=np.linspace(0.,mc.hardware()["inner_mm"],101)**2
        expect=(1+z[2:,None])*(2.-3.*inner+5.*inner**2-9.*inner**3)
        np.testing.assert_allclose(CubicSpline(r*r,samples,axis=1)(inner),expect,atol=1.e-12)
        flux=_flux_coefficients(r,samples)
        np.testing.assert_allclose(flux[:,0,2],-.75*(1+z[2:]),atol=1.e-12)

    def test_wound_default_and_mechanical_clearance(self):
        report=dict(illumination=dict(geometry="split_return"),field_sha256="test")
        with (patch.object(pj,"objective_current",return_value=self.config["objective_A"]),
              patch("temsim.fem.normal_default.matches_relay",return_value=True),
              patch.object(ic,"apply_trim",side_effect=AssertionError("Prescribed OL trim called"))):
            tr,rec=pj.solve_projector(self.profile,report,"imaging","camera")
        cal=rec["calibration"]
        self.assertEqual(tr.cs_index,-1)
        self.assertTrue(cal["physical_objective"])
        self.assertNotIn("chromatic_trim",cal)
        self.assertEqual(len(cal["intermediate_planes"]["images"]),4)
        self.assertAlmostEqual(rec["validation"]["a_norm"],100000.,delta=.01)
        spec=rec["field"]["post_objective"]
        self.assertEqual(spec["local_sha256"],cal["image_corrector"]["local_sha256"])
        self.assertEqual(spec["hardware"],mc.hardware())
        self.assertLess(abs(spec["leakage"]["sample_T"]),1.e-6)
        self.assertLess(spec["leakage"]["upstream_peak_T"],1.e-4)
        self.assertEqual(len(rec["field"]["transfer_fem"]["periodic"]["names"]),51)
        self.assertTrue(rec["field"]["transfer_fem"]["dense_tail"])
        self.assertAlmostEqual(tr.radii.min(),mc.hardware()["inner_mm"])
        theta=np.pi*np.arange(24)/12.
        e=cal["energy_ev"]
        on,_=rays(tr,cal,np.sin(.030),theta,e)
        self.assertLess(abs(on).max(),.0015)
        off,_=rays(tr,cal,np.sin(.030),theta,e+np.array([-.34,.34])[:,None])
        self.assertLess(np.mean(abs(off)**2)**.5,.058)
