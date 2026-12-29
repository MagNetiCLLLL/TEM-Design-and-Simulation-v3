"""Physical image-corrector conventions and end-to-end tests without historical output files."""
import json
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from temsim.fem import image_column as col, projector as pj
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_transport import _rhs
from temsim.paths import project_root
from tools.nanoprobe_total_field.image_corrector_fit import rays


class ImageTransferTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.controls = json.loads((project_root()/"configs/physics/normal_projector_3d.json").read_bytes())

    def test_winding_drives_and_positions(self):
        entries = self.controls["branches"]
        self.assertEqual(len(entries), 3)
        self.assertEqual(len({row["hp2_rad"] for row in entries}), 1)
        for row in entries:
            self.assertEqual(set(row["insert_A"]), set(col.CENTRES))
            for key in ("HP1", "HP2"):
                self.assertEqual(bool(row["insert_A"][key]), row["mode"] == "imaging")
                for stage in col.ROUND:
                    self.assertGreater(abs(col.CENTRES[key]-col.CENTRES[stage]), 19.+20.)
        self.assertNotEqual(entries[0]["insert_A"]["HP1"], entries[0]["insert_A"]["HP2"])
        with self.assertRaisesRegex(ValueError, "winding"):
            col.assemble(None, None, None, dict(entries[0],insert_A={}))

    def test_hex_fringe_with_longitudinal_field_and_rotated_poles(self):
        # Independent numerical gradient of the local scalar potential.
        x, y, u, v = .071, -.035, .012, -.002
        for theta in (0., .103):
            def scalar(x,y,z):
                g = 3.+2.*z+.25*z**2-.2*z**3/6.
                second = .5-.2*z
                poly = ((x+1j*y)*np.exp(-1j*theta))**3/3
                return poly.imag*(g-(x*x+y*y)*second/16.)
            p = np.array([x,y,0.])
            bx,by,bz = [(scalar(*(p+d))-scalar(*(p-d)))/2.e-7 for d in 1.e-7*np.eye(3)]
            field = np.array([[1., np.cos(3*theta), np.sin(3*theta), 3.,2.,.5,-.2]])
            tx,ty = np.array([u,v])/np.sqrt(1.-u*u-v*v)
            actual = _rhs((x,y,u,v),np.zeros((1,1,4)),1.,0,.52,field)
            np.testing.assert_allclose(actual,[tx,ty,.52*(by-ty*bz),.52*(tx*bz-bx)],atol=2.e-11)

    def test_live_image_winding_on_off(self):
        # Only replace the source selector. All field solves and all rays are live.
        profile = load_profile(default_fem_profile())
        g = col.geometry(profile,"camera")
        self.assertAlmostEqual(g.detector_z_mm,3586.65)
        report = dict(illumination=dict(geometry="split_return"),field_sha256="synthetic-source")
        with (patch.object(pj,"objective_current", return_value=self.controls["objective_A"]),
              patch("temsim.fem.normal_default.matches_relay",return_value=True)):
            tr, record = pj.solve_projector(profile,report,"imaging","camera",original_insert=True)
        cal = record["calibration"]
        self.assertEqual(cal["branch"],"normal-b-projection-v3")
        self.assertEqual(tr.cs_index,-1)
        self.assertNotIn("cs_corrector",cal)
        self.assertEqual(len(cal["intermediate_planes"]["images"]),4)
        self.assertAlmostEqual(record["validation"]["a_norm"],1.e5,delta=.01)
        self.assertTrue(set(col.CENTRES.values()) <= set(tr.z[tr.obs]))
        angle = np.arange(18)*np.pi/9
        e, _ = rays(tr,cal,np.sin(.03),angle,300000.)
        self.assertLess(abs(e).max(),.08)
        np.testing.assert_allclose(e[:6],e[6:12],atol=1.e-6)
        self.assertGreater(np.ptp(abs(e)),.001)
        tr.hexes[:,3:] = 0.
        off, _ = rays(tr,cal,np.sin(.03),angle,300000.)
        self.assertGreater(abs(off).min(),25.)

    def test_joint_image_pencils_and_installed_shield(self):
        profile = load_profile(default_fem_profile())
        report = dict(illumination=dict(geometry="split_return"),field_sha256="synthetic-source")
        with (patch.object(pj,"objective_current", return_value=self.controls["objective_A"]),
              patch("temsim.fem.normal_default.matches_relay",return_value=True)):
            tr, rec = pj.solve_projector(profile,report,"imaging","camera",prior_joint=True)
        cal = rec["calibration"]
        self.assertEqual(tr.cs_index,-1)
        self.assertEqual(len(cal["intermediate_planes"]["images"]),4)
        self.assertAlmostEqual(rec["validation"]["a_norm"],1.e5,delta=.01)
        self.assertTrue(rec["field"]["transfer_fem"]["shield"])
        self.assertEqual(cal["image_corrector"]["revision"], col.REVISION)
        self.assertTrue(set(col.JOINT_CENTRES.values()) <= set(tr.z[tr.obs]))
        phi = np.pi*np.arange(36)/18.
        on, _ = rays(tr,cal,np.sin(.03),phi,300000.)
        self.assertLess(abs(on).max(),.002)
        np.testing.assert_allclose(on[:12],on[12:24],atol=1.e-6)
        tr.hexes[tr.hexes[:,0] == 3.,3:] = 0.
        off, _ = rays(tr,cal,np.sin(.03),phi,300000.)
        self.assertLess(abs(np.fft.fft(on)[-6]),.02*abs(np.fft.fft(off)[-6]))

    def test_band_trim_roundtrip_and_invalid_channels(self):
        from tools.nanoprobe_total_field.image_band_fit import initial, setting
        cfg = json.loads((project_root()/"configs/physics/normal_projector_band.json").read_bytes())
        entry = next(item for item in cfg["branches"] if item["mode"]=="imaging")
        x,y = initial(entry)
        self.assertEqual(x.shape,(12,))
        replay = setting(x,y,entry["hp2_rad"],entry["reference_energy_eV"])
        for key in ("insert_A","trim_rad","drives_A"):
            self.assertEqual(entry[key].keys(),replay[key].keys())
            for name,value in entry[key].items():
                self.assertAlmostEqual(replay[key][name],value)
        with self.assertRaisesRegex(ValueError,"winding"):
            col.assemble(None,None,None,dict(entry,trim_rad={"HX1":0.}))
        with self.assertRaisesRegex(ValueError,"winding"):
            col.assemble(None,None,None,dict(entry,mode="diffraction"))

    def test_previous_chromatic_setting_at_specimen_mean(self):
        profile = load_profile(default_fem_profile())
        report = dict(illumination=dict(geometry="split_return"),field_sha256="synthetic-source")
        with (patch.object(pj,"objective_current", return_value=self.controls["objective_A"]),
              patch("temsim.fem.normal_default.matches_relay",return_value=True)):
            tr, rec = pj.solve_projector(profile,report,"imaging","camera", prior_chromatic=True)
        cal = rec["calibration"]
        self.assertTrue(cal["band_optimized"])
        self.assertTrue(cal["chromatic_trim"])
        self.assertEqual(rec["field"]["post_objective"]["axis_coefficients_T"],
                         cal["image_corrector"]["post_axis_T"])
        self.assertEqual(cal["high_tension_V"],300000.)
        self.assertAlmostEqual(cal["energy_ev"],300000.55,delta=.005)
        self.assertEqual(tr.cs_index,-1)
        self.assertEqual(len(cal["intermediate_planes"]["images"]),4)
        self.assertAlmostEqual(rec["validation"]["a_norm"],1.e5,delta=.01)
        self.assertTrue(set(col.AUX.values()) <= set(tr.z[tr.obs]))
        phi = np.pi*np.arange(24)/12
        origin = np.array([0.,1.536,1.536j])[:,None]
        on, _ = rays(tr,cal,np.sin(.03),phi,cal["energy_ev"],origin)
        self.assertLess(abs(on[0]).max(),.0015)
        self.assertLess(np.sqrt(np.mean(abs(on[1:]-on[:1])**2)),.035)
        # A common calibration for both tails. No per-energy refocusing.
        side, _ = rays(tr,cal,np.sin(.03),phi,cal["energy_ev"]+np.array([-.34,.34])[:,None])
        self.assertLess(np.sqrt(np.mean(abs(side)**2)),.061)
        from tools.nanoprobe_total_field.image_joint_audit import coefficients
        u = np.linspace(.001,.030,30)
        polar,_ = rays(tr,cal,u[:,None],phi,cal["energy_ev"])
        self.assertLess(abs(coefficients(u,polar)["9"]["C50_mm"]),.01)

    def test_joint_skew_and_normal_gradient(self):
        x,y,u,v = .072,-.036,.014,-.012
        tx,ty = np.array([u,v])/np.sqrt(1.-u*u-v*v)
        for slot, n in ((1,3),(3,6),(4,3),(5,3)):
            def potential(x,y,z):
                g = 3.+2.*z+.25*z**2-.2*z**3/6.
                k = -.5+.12*z+.4*z**2+.1*z**3/6.
                curv = complex(.5-.2*z,-.8-.1*z)
                corr = (x*x+y*y)*curv/(4*(n+1))
                return ((x+1j*y)**n*(complex(g,-k)-corr)).imag/n
            p = np.array([x,y,0.])
            bx,by,bz = [(potential(*(p+d))-potential(*(p-d)))/2.e-7 for d in 1.e-7*np.eye(3)]
            fields = np.array([[slot,1.,0.,3.,2.,.5,-.2,-.5,.12,.8,.1]])
            actual = _rhs((x,y,u,v),np.zeros((1,1,4)),1.,0,.52,fields)
            np.testing.assert_allclose(actual,[tx,ty,.52*(by-ty*bz),.52*(tx*bz-bx)],rtol=1.e-8,atol=2.e-12)
