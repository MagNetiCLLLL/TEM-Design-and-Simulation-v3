"""A passive diffraction receiver must conserve all native electron counts."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import ronchi_camera as rc
from temsim.fem.camera_counts import audit_camera
from temsim.fem.diffraction import wavelength_nm


def linear_camera(length=50., angle=0., edge=.08, size=64):
    u = np.linspace(0., edge, 21)
    xy = u*length*np.exp(1j*angle)
    geometry = dict(pixels=size, pitch_um=50.)
    table = np.column_stack((u, xy.real, xy.imag))
    return rc.Camera(dict(geometry=geometry), 0., np.array([299998., 300002.]), np.stack([table]*2))


class PassiveCameraTests(unittest.TestCase):
    def test_uniform_rotated_band_has_no_holes(self):
        # The whole square covers the active area even after a 31 degree rotation.
        # An angle cell spans more than two pixels in each direction.
        power = np.full((52, 52), 1./52**2)
        angle = .5411
        factor = np.full(120, 50.*np.exp(1j*angle))
        for subdivision in (1, 2):
            image, blocked, missed = rc._project_cells(power, .0023, .05, 64, .2,
                                                       factor, subdivision)
            self.assertEqual(blocked, 0.)
            self.assertTrue(np.all(image > 0.))
            np.testing.assert_allclose(image, 1./(52*2.3)**2, rtol=1.e-11, atol=1.e-16)
            self.assertAlmostEqual(float(image.sum()+missed), 1.)

    def test_signed_rotation_and_detector_edge(self):
        p = np.zeros((16, 16))
        p[8, 11] = .5
        p[8, 0] = .5
        factor = np.full(20, 50.j)
        image, blocked, missed = rc._project_cells(p, .002, .05, 18, .012, factor, 1)
        self.assertAlmostEqual(blocked, .5)
        self.assertAlmostEqual(missed, 0.)
        expected = np.zeros_like(image)
        expected[14:16,8:10] = .125
        np.testing.assert_allclose(image, expected, rtol=1.e-12, atol=1.e-16)
        # Retracting the aperture loses the same electron to the sensor boundary.
        image, blocked, missed = rc._project_cells(p, .002, .05, 18, .02, factor, 1)
        self.assertEqual(blocked, 0.)
        self.assertAlmostEqual(missed, .5)

    def test_no_normalization_no_specimen_template_and_auditable_landings(self):
        e, n = 300000., 64
        pitch = wavelength_nm(e)/(.002*n)
        camera = linear_camera()
        p = np.zeros((n, n))
        p[32,32] = .7
        p[32,9] = .2
        q = np.zeros_like(p)
        q[21,32] = 1.
        image, events, stats = rc.expose(camera, [(e,.25,p), (e,.75,q)], pitch_nm=pitch,
                                          current_pa=100., exposure_ms=1., seed=422)
        self.assertEqual(audit_camera(image, events, stats), stats["audit"])
        self.assertAlmostEqual(stats["probability"]["unresolved"], .025)
        self.assertAlmostEqual(stats["probability"]["missed"], .05)
        self.assertAlmostEqual(stats["probability"]["detected"], .925)
        self.assertEqual(int(image.sum()), stats["counts"]["detected"])
        self.assertEqual(np.count_nonzero(image), 8)
        self.assertEqual(stats["counts"]["blocked"], 0)
        image[0, 0] += 1
        with self.assertRaises(ValueError):
            audit_camera(image, events, stats)

    def test_missing_band_is_never_recovered_as_a_camera_electron(self):
        e, n = 300000., 64
        pitch = wavelength_nm(e)/(.005*n)
        power = np.zeros((n,n))
        power[0,0] = .5
        image, _, stats = rc.expose(linear_camera(), [(e,1.,power)], pitch_nm=pitch,
                                    current_pa=10., exposure_ms=12., seed=15)
        self.assertEqual(image.sum(), 0)
        self.assertEqual(stats["channels"][0]["beyond_calibrated_band"], .5)
        self.assertEqual(stats["counts"]["unresolved"], stats["counts"]["incident"])

    def test_invalid_inputs_and_tampered_mapping(self):
        camera = linear_camera()
        p = np.ones((8, 8))/64.
        for e, mass, power in ((300003.,1.,p), (300000.,.9,p), (300000.,1.,2.*p),
                               (300000.,1.,-p), (300000.,1.,p.astype(complex))):
            with self.assertRaises(ValueError):
                rc.expose(camera, [(e,mass,power)], pitch_nm=.005, current_pa=100.,
                          exposure_ms=10., seed=1)
        with TemporaryDirectory() as root:
            path = Path(root)/"map.npz"
            rc._cache(path, "probe", camera)
            with np.load(path, allow_pickle=False) as archive:
                fields = dict(archive)
            fields["samples"][0,-1,-1] += .05
            np.savez(path, **fields)
            with patch.object(rc, "_identity", return_value="probe"):
                with self.assertRaisesRegex(ValueError, "Corrupt"):
                    rc.calibrate({}, {}, cache=path)

    def test_illumination_family_must_be_explicit(self):
        for mode in ("micro_probe", "nano_probe_large_angle", None):
            with self.assertRaisesRegex(ValueError, "Nanoprobe"):
                rc.calibrate({}, {"illumination": {"mode": mode}})
