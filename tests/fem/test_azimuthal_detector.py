"""Conservation and direction checks for the non-axisymmetric diffraction map."""
import unittest

import numpy as np

from temsim.fem import ronchi_camera as rc
from temsim.fem.camera_counts import audit_camera
from temsim.fem.diffraction import wavelength_nm


def image(z, energy, strength):
    # A rotated round lens plus a quadratic kick from a hexapole.
    return (40.+.1*(energy-300000.))*np.exp(.41j)*z+strength*np.conj(z)**2


def camera(strength=50., angles=48):
    energies = np.array([299996., 300000., 300004.])
    u = np.linspace(0., .08, 81)
    phi = np.arange(angles)*2.*np.pi/angles
    rays = np.exp(1j*phi[:, None])*u
    xy = image(rays[None, :, :], energies[:, None, None], strength)
    table = np.stack((np.broadcast_to(u, xy.shape), xy.real, xy.imag), axis=-1)
    return rc.Camera(dict(geometry=dict(pixels=104, pitch_um=50.)), 0., energies, table)


class AzimuthalDetectorTests(unittest.TestCase):
    def test_rotated_circular_map_matches_original_at_aperture_and_sensor_edges(self):
        polar = camera(strength=0., angles=11)
        radial = rc.Camera(polar.receipt, polar.bz_t, polar.energies, polar.samples[:, 0])
        power = np.random.default_rng(101).uniform(size=(88, 88))
        power /= power.sum()
        for e in (299996., 300001.5, 300004.):
            a, b, c = rc._project_cells(power, .002, .05, 104, *rc._transfer(radial, e), 1)
            x, y, z = rc._project_cells(power, .002, .05, 104, *rc._transfer(polar, e), 1)
            np.testing.assert_allclose(a, x, atol=3.e-16)
            self.assertAlmostEqual(b, y)
            self.assertAlmostEqual(c, z)
            self.assertGreater(min(b, c), 0.)
            self.assertAlmostEqual(x.sum()+y+z, 1.)

    def test_polar_interpolation_tracks_threefold_kick_across_seam(self):
        e = 299998.
        edge, factor = rc._transfer(camera(), e)
        radius = .03457
        t = radius*(factor.shape[-1]-1)/edge
        for angle in np.linspace(-np.pi, np.pi, 241):
            incident = radius*np.exp(1j*angle)
            value = rc._landing_factor(factor, int(t), t-int(t), incident.real, incident.imag)
            self.assertLess(abs(incident*value-image(incident, e, 50.)), .00008)
        for angle in (0., np.pi):
            def near(phi):
                return rc._landing_factor(factor, 20, .12, np.cos(phi), np.sin(phi))
            self.assertAlmostEqual(abs(near(angle-1.e-9)-near(angle+1.e-9)), 0., delta=1.e-8)

    def test_exit_kick_breaks_inversion_symmetry_without_inventing_current(self):
        e = 300000.
        step = .002
        power = np.zeros((104, 104))
        power[52, 52-15] = power[52, 52+15] = .35
        power[52, 52+44] = .17
        cam = camera()
        raster, blocked, missed = rc._project_cells(power, step, .05, 104, *rc._transfer(cam, e), 2)
        self.assertAlmostEqual(blocked, .17)
        self.assertAlmostEqual(missed, 0.)
        self.assertAlmostEqual(raster.sum(), .70)
        centroid = np.average((np.arange(104)+.5-52)*.05, weights=raster.sum(axis=0))
        self.assertAlmostEqual(centroid, 50.*.03**2, delta=.003)
        raw, events, stats = rc.expose(cam, [(e, 1., power)], pitch_nm=wavelength_nm(e)/(104*step),
                                        current_pa=10., exposure_ms=50., seed=299)
        self.assertEqual(audit_camera(raw, events, stats), stats["audit"])
        self.assertAlmostEqual(stats["probability"]["unresolved"], .13)
        self.assertAlmostEqual(stats["probability"]["blocked"], .17)
        self.assertAlmostEqual(stats["probability"]["detected"], .70)

    def test_refuse_inconsistent_energy_grids_and_missing_angles(self):
        for cam in (camera(angles=3), camera()):
            if cam.samples.shape[1] > 3:
                cam.samples[-1, 0, 1, 0] *= 1.01
            with self.assertRaises(ValueError):
                rc._transfer(cam, 299998.)
