"""Fixed-coordinate tests for signed image and diffraction camera diagnostics."""
import unittest

import numpy as np

from temsim.fem.tem_exit import silicon_110_unit
from tools.nanoprobe_total_field import tem_doublet_check as check


class DoubletTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        _, half = silicon_110_unit(30.72)
        cls.sep = 200.*half
        cls.spec = dict(pixels=768, pitch_nm=.004, lattice_nm=cls.sep*.004,
                        column_separation_nm=cls.sep*.001, axis_x="[001]", axis_y="[1,-1,0]")

    def setup_image(self, pitch, angle):
        cal = dict(a=-100000., rotation_rad=angle-np.pi)
        meta = dict(specimen=self.spec, projection=dict(geometry=dict(pitch_um=pitch*.1), calibration=cal),
                    transfer=dict(object_pixel_nm=pitch*.001, axis_rotation_rad=angle))
        axis = (np.arange(64)+.5-32)*pitch
        z = (axis[None, :]+1j*axis[:, None])*np.exp(-1j*angle)
        sites = abs(abs(z.real)-self.sep/2.) < 25.
        return meta, sites & (abs(z.imag) < 25.)

    def test_contrast_polarity_and_rotation(self):
        for angle in (-1.63, .39):
            meta, site = self.setup_image(25., angle)
            blank = np.full(site.shape, 1000)
            for count, label in ((1750, "bright"), (190, "dark")):
                si = np.where(site, count, blank)
                report = check.imaging(si, blank, meta)
                self.assertEqual(report["status"], "RESOLVED")
                self.assertEqual(report["raw_extrema"], label)
                self.assertEqual(report["ratio_extrema"], label)
                self.assertAlmostEqual(report["separation_pixels"], self.sep/25.)
                self.assertAlmostEqual(report["midpoint_dip_vs_weaker_site"], 1.-1000/count)
                prior = check.imaging(si, None, meta)
                self.assertEqual(prior["status"], "CONTROL ONLY")
                self.assertIsNone(prior["ratio_extrema"])
                self.assertEqual(prior["raw_extrema"], label)

    def test_stationary_probe_shape_or_one_column_is_insufficient(self):
        meta, site = self.setup_image(25., -.11)
        blank = np.where(site, 2000, 1000)
        report = check.imaging(blank*2, blank, meta)
        self.assertEqual(report["raw_extrema"], "bright")
        self.assertEqual(report["ratio_extrema"], "none")
        self.assertEqual(report["status"], "NOT DEMONSTRATED")
        blank[:, :32] = 1000
        report = check.imaging(blank, np.full(site.shape, 1000), meta)
        self.assertEqual(report["status"], "NOT DEMONSTRATED")

    def test_sampling_and_sign_are_checked(self):
        meta, site = self.setup_image(280., -.8)
        frame = np.full(site.shape, 10)
        self.assertEqual(check.imaging(frame, frame, meta)["status"], "UNDERSAMPLED")
        meta["transfer"]["axis_rotation_rad"] += np.pi
        with self.assertRaisesRegex(ValueError, "rotation"):
            check.imaging(frame, frame, meta)

    def test_incident_boxes_integrate_a_known_periodic_profile(self):
        x = (np.arange(100)-50)*.01
        intensity = np.broadcast_to(1.+.5*np.sin(2.*np.pi*x), (100, 100))
        masses = check._boxes(intensity, .01, .5)
        for name, k in (("left", -1), ("middle", 0), ("right", 1)):
            self.assertAlmostEqual(masses[name], .05**2*(1.+.5*k*np.sinc(.05)), places=13)

    def test_angular_map_and_vacuum_annulus_from_native_pixel_addresses(self):
        meta = dict(specimen=dict(self.spec, wavelength_nm=.002, energy_eV=300000.),
                    projection=dict(geometry=dict(pitch_um=50.)),
                    transfer=dict(channels=[dict(sampled_edge_mrad=30.)]))
        u = np.linspace(0., .1, 25)
        radial = dict(energy_eV=300000., u_rad=u, x_mm=0.*u, y_mm=-50.*u)
        si = np.zeros((128, 128), dtype=int)
        # One camera row corresponds to one mrad in the small-angle limit.
        si[64-15, 64] = 81
        si[64-41, 64] = 23
        vacuum = np.zeros_like(si)
        vacuum[64-41, 64] = 7
        report = check.diffraction(si, vacuum, meta, radial)
        self.assertEqual(report["ring_35_45_mrad"]["si"], 23)
        self.assertEqual(report["ring_35_45_mrad"]["vacuum"], 7)
        self.assertEqual(sum(r["si"] for r in report["profile"]), 104)
        positive = next(r for r in report["nominal_centres"] if r["hkl"] == [0, 0, 4])
        self.assertEqual(positive["si"], 81)
        self.assertTrue(positive["overlaps_central_disk"])
        with self.assertRaisesRegex(ValueError, "annulus"):
            check.diffraction(si[:64, :64], vacuum[:64, :64], meta, radial)
