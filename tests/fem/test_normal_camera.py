"""Normal B illumination, wide image propagation and an independent camera audit."""
from __future__ import annotations

import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.normal_camera import audit_normal, source_nodes
from temsim.fem.tem_camera import exposure
from temsim.fem.tem_transfer import _wide_image, wide_image_map
from tools.nanoprobe_total_field.normal_camera_audit import _summary


class NormalCameraTests(unittest.TestCase):
    def test_enclosed_camera_counts_use_actual_pixel_centres(self):
        frame = np.zeros((8, 8), np.int64)
        frame[4, 4], frame[6, 4] = 60, 40
        meta = dict(mode="imaging", projection=dict(
            calibration=dict(intermediate_planes=dict(images=[]), magnification=100000.),
            geometry=dict(pitch_um=28.)), transfer=dict(channels=[], object_pixel_nm=.28),
            counts=dict(detected=100), objective_um=100., stats=dict(expected=dict(detected=100.)),
            files={"camera.tif":"digest"})
        info = _summary(frame, meta)
        self.assertAlmostEqual(info["r50_mm"], .028*np.hypot(.5, .5))
        self.assertAlmostEqual(info["r95_mm"], .028*np.hypot(2.5, .5))
        self.assertAlmostEqual(info["nyquist_period_nm"], .56)

    def test_normal_does_not_fall_back_to_a_parallel_example(self):
        report = dict(illumination=dict(mode="nano_probe", geometry="split_return"))
        with patch("temsim.fem.projector.trial_trace", return_value=(report, {})), \
             patch("temsim.fem.tem_camera.camera_axes", return_value={}), \
             patch("temsim.fem.projector.solve_projector", side_effect=ValueError("Stop at projector")) as solve:
            for mode, scale, aperture in (("imaging", 100000., 100.), ("diffraction", 50., 280.)):
                with self.assertRaisesRegex(ValueError, "Stop at projector"):
                    exposure({}, mode, illumination="trial", baseline=True)
                args, opts = solve.call_args
                self.assertEqual(args[1:], (report, mode, "camera"))
                self.assertEqual((opts["target"], opts["objective_um"]), (scale, aperture))
                self.assertTrue(opts["baseline"])

    def test_translation_nodes_preserve_current_centroid_and_covariance(self):
        rng = np.random.default_rng(2715)
        offsets = rng.normal(size=(401, 2)) @ np.array([[.09, .015], [.03, .08]])+[.1, -.054]
        weights = rng.random(len(offsets))
        weights /= weights.sum()
        nodes, masses = source_nodes(offsets, weights, 8)
        self.assertEqual(len(nodes), 8)
        self.assertAlmostEqual(masses.sum(), 1.)
        np.testing.assert_allclose(masses @ nodes, weights @ offsets, atol=1.e-14)
        np.testing.assert_allclose((nodes.T*masses) @ nodes, (offsets.T*weights) @ offsets, atol=1.e-14)
        with self.assertRaisesRegex(ValueError, "quadrature"):
            source_nodes(offsets, .3*weights, 8)

    def test_wide_image_has_correct_origin_and_enclosed_flux(self):
        # Compare with a direct unitary transform on a smaller, tractable grid.
        u = np.linspace(0., .022, 61)
        radial = dict(u_rad=u, x_mm=np.zeros_like(u), y_mm=np.zeros_like(u))
        cal = dict(a=100000., rotation_rad=.1)
        spec = dict(pixels=128, pitch_nm=.02, wavelength_nm=.002, illumination_radius_nm=1.28)
        mapping = wide_image_map(radial, cal, spec, 0.)
        width, kernel, diag = mapping
        self.assertGreater(diag["image_width_nm"], 2.*spec["illumination_radius_nm"])
        self.assertLess(diag["image_pitch_nm"]*u[-1]/spec["wavelength_nm"], .25)
        yy, xx = np.indices((128, 128))
        wave = np.exp(-.5*(((yy-64+12)/3)**2+((xx-64-19)/3)**2)).astype(complex)
        wave /= np.linalg.norm(wave)
        wave *= np.exp(2j*np.pi*(xx-64)*.02*9.)
        result = _wide_image(wave, mapping)
        m = len(kernel)//2
        spectrum = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(
            np.pad(wave, (width-128)//2)), norm="ortho"))
        block = spectrum[width//2-m:width//2+m+1, width//2-m:width//2+m+1]
        expected = np.sum(np.abs(block*kernel)**2)
        self.assertLess(expected, .99)
        self.assertAlmostEqual(result.sum(dtype=float), expected, delta=1.e-6)
        peak = np.unravel_index(result.argmax(), result.shape)
        np.testing.assert_allclose((np.array(peak)-len(result)//2)*diag["image_pitch_nm"],
                                   [-.24, .38], atol=diag["image_pitch_nm"])

    def test_recount_detects_reassigned_channel_current_or_pixel_mass(self):
        values = dict(unresolved=.02, blocked=.18, missed=.1, detected=.7)
        sample = dict(**values, transmitted_fraction=.98, fraction=1.)
        channels = []
        radial = {}
        for i in range(3):
            energy = 300000.+i
            radial[f"group_{i}_u_rad"] = np.linspace(0., .05, 1024)
            radial[f"group_{i}_energy_eV"] = energy
            channels.append(dict(energy_eV=energy, current_uA=.0001, fraction=1./3, rays=100,
                                 nodes=[sample], transfer=dict(pupil_mrad=50.), cutoff_mrad=150.))
        probability = np.full((4, 4), .7/16)
        meta = dict(mode="diffraction", source="trial", current_pa=300.,
                    source_density=dict(rays=300, sample_pA=300.),
                    transfer=dict(channels=channels, representative_group=1),
                    stats=dict(shape=[4, 4], probability=values))
        audit_normal(meta, radial, probability)
        with self.assertRaisesRegex(ValueError, "channel weights"):
            audit_normal(meta, radial, .9*probability)
        channels[1]["current_uA"] *= .5
        with self.assertRaisesRegex(ValueError, "current"):
            audit_normal(meta, radial, probability)
