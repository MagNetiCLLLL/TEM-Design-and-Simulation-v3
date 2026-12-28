"""Field dependence and physical fine-pixel integration in Normal B imaging."""
from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np

from temsim.fem.projector_geometry import ProjectorGeometry
from temsim.fem.tem_angular import BRANCH
from temsim.fem.tem_camera import exposure
from temsim.fem.tem_field_camera import (
    _integrate_squares, _jacobian, fine_image, fine_map, fit_field, sensor,
)
from tools.nanoprobe_total_field.normal_camera_audit import _branch


def synthetic(*, distortion=.02):
    cal = dict(branch=BRANCH, mode="imaging", detector="camera", target=100000.,
               a=-1.e5, rotation_rad=np.pi/2)
    edge = .04
    sites = np.array([0j, 1., -1., 1j, -1j])*1.536e-6

    def matrix(t, phi):
        # h = (x + a(x^2-y^2), y - 2axy). Measured M = Dh^(-T).
        z = t[:, None]*np.exp(1j*phi)*2.*distortion
        return np.linalg.inv(np.stack([1.+z.real, -z.imag, -z.imag, 1.-z.real],
                                      axis=-1).reshape(z.shape+(2, 2)))

    phi = np.arange(24)*2.*np.pi/24
    u = np.linspace(0., edge-5.e-6, 13)
    check = np.arange(12)*2.*np.pi/12+np.pi/36.
    mm = matrix(np.array([.25, .5, .8, .95]), check)
    expected = np.einsum("...ij,sj->...si", mm, np.stack((sites.real, sites.imag), axis=-1))
    hits = (expected[..., 0]+1j*expected[..., 1])*np.exp(1j*cal["rotation_rad"])*cal["a"]
    radial = dict(field_u_rad=u, field_phi_rad=phi, field_jacobian=matrix(u/edge, phi),
                  field_test_phi_rad=check, field_test_xy_mm=np.stack((hits.real, hits.imag), axis=-1),
                  field_site_mm=sites, edge_field_error_mm=.006, u_rad=np.linspace(0., edge, 100))
    for key, radii, angle in (("polar", np.linspace(0., edge, 33), 0.),
                              ("held", np.linspace(.01, .035, 9), np.pi/36)):
        radial[key+"_u_rad"] = radii
        radial[key+"_phi_rad"] = np.arange(36)*2.*np.pi/36+angle
        radial[key+"_xy_mm"] = np.zeros((len(radii), 36, 2))
    return radial, cal


class FieldCameraTests(unittest.TestCase):
    def test_signed_laboratory_mapping_inverts_off_axis_rays(self):
        radial, cal = synthetic()
        h, phase, details = fit_field(radial, cal, .002, 0.)
        derivative = _jacobian(h, radial["field_u_rad"]/.04, radial["field_phi_rad"])
        np.testing.assert_allclose(derivative, np.linalg.inv(radial["field_jacobian"]), atol=2.e-12)
        self.assertLess(details["field_max_nm"], 1.e-10)
        self.assertGreater(details["raw_field_max_nm"], .05)
        np.testing.assert_allclose(phase, 0.)
        radial["field_test_xy_mm"][0, 1, 2, 0] += .004
        with self.assertRaisesRegex(ValueError, "validation site"):
            fit_field(radial, cal, .002, 0.)

    def test_box_response_matches_analytic_integral_and_half_pixel_phase(self):
        block = np.zeros((7, 7), complex)
        block[3, 3:5] = 1.
        for factor in (2, 3, 4):
            cells = 24
            rows = _integrate_squares(block, factor*cells, factor)
            x = (np.arange(cells)+.5-cells/2)/cells
            truth = 2.*(1.+np.sinc(1./cells)*np.cos(2.*np.pi*x))/cells**2
            np.testing.assert_allclose(rows, np.broadcast_to(truth, rows.shape), atol=5.e-16)
            self.assertAlmostEqual(rows.sum(), 2.)

    def test_sensor_rotates_amplitudes_and_preserves_transmitted_flux(self):
        radial, cal = synthetic(distortion=0.)
        spec = dict(pixels=96, pitch_nm=.025, wavelength_nm=.006)
        mapping = fine_map(radial, cal, spec, 0., 96, {})
        wave = np.zeros((96, 96), complex)
        wave[48, 55] = 1.
        frame, passed, err, _ = fine_image(wave, mapping, 128)
        self.assertAlmostEqual(frame.sum(), passed)
        self.assertLess(passed, .1)
        self.assertLess(abs(err), 1.e-10)
        i, j = np.unravel_index(np.argmax(frame), frame.shape)
        self.assertIn(i, (56, 57))
        self.assertIn(j, (63, 64))
        refined = fine_image(wave, mapping, 128, refine=True)[0]
        np.testing.assert_allclose(frame, refined, atol=1.e-13)

    def test_sensor_swap_preserves_the_recording_plane_and_physical_stops(self):
        _, cal = synthetic()
        geometry = ProjectorGeometry(100., "camera", 400., 0., 28.672, 2048,
            ((100., 400., 10., "bore"),),
            tuple((s, 200.) for s in ("haadf", "flu_screen", "df", "bf", "camera", "diffraction_lens",
                                        "intermediate_lens", "projector_lens_1", "projector_lens_2")))
        tracer = SimpleNamespace(geometry=geometry)
        projection = dict(geometry=geometry.summary(), calibration=cal)
        sensor(tracer, projection, 28.)
        self.assertIs(tracer.geometry, geometry)
        sensor(tracer, projection)
        self.assertEqual(tracer.geometry.outer_mm, 2.56)
        self.assertEqual(tracer.geometry.detector_z_mm, 400.)
        self.assertEqual(tracer.geometry.stops, geometry.stops)
        self.assertEqual(projection["geometry"]["pitch_um"], 2.5)
        cal.update(mode="diffraction")
        with self.assertRaisesRegex(ValueError, "fine sensor"):
            sensor(tracer, projection, 2.5)

    def test_prior_joint_is_a_separate_selection(self):
        cal = dict(branch=BRANCH, image_corrector=dict(revision="joint-2026"), band_optimized=True)
        meta = dict(projection=dict(calibration=cal), baseline=False)
        self.assertEqual(_branch(meta), 5)
        meta["prior_joint"] = True
        with self.assertRaisesRegex(ValueError, "branch"):
            _branch(meta)
        with self.assertRaisesRegex(ValueError, "either"):
            exposure({}, "imaging", prior_joint=True, original_insert=True)
