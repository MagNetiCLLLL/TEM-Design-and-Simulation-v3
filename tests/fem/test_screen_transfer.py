"""A live projection supplies its own detector plane, aperture and angular map."""
from types import SimpleNamespace
import unittest

import numpy as np

from temsim.fem import screen_transfer as screen
from temsim.fem.camera_counts import audit_camera
from temsim.fem.diffraction import wavelength_nm
from temsim.fem.projector_geometry import ProjectorGeometry


class PencilTracer:
    def __init__(self, detector="flu_screen", length=50., stop=.08, rotate=.4, fold=False):
        disk = detector == "flu_screen"
        self.length = length
        self.stop = stop
        self.rotation = rotate
        self.fold = fold
        self.geometry = ProjectorGeometry(10., detector, 2000., 0., 40. if disk else 2.,
                                          None if disk else 64, ((10., 2000., 10., "wall"),),
                                          tuple(dict(haadf=1900., flu_screen=2000., df=2200., bf=2300., camera=2400.,
                                                     diffraction_lens=300., intermediate_lens=400.,
                                                     projector_lens_1=500., projector_lens_2=600.).items()))
        self.radii = np.array([10.])
        self.hexes = None
        self.sample_bz_t = -2.
        self.receipt = dict(geometry=self.geometry.summary(), validation=dict(status="PASS"),
                            calibration=dict(detector=detector, detector_z_mm=2000., mode="diffraction",
                                             camera_length_mm=length, energy_ev=300000.))

    def trace(self, p, energy, *, canonical, keep):
        assert canonical and keep == 0
        u = p[:, 2]+1j*p[:, 3]
        beyond = np.abs(u) >= self.stop
        z = u*(self.length + (energy-300000.)*.005)*np.exp(1j*self.rotation)
        if self.fold:
            z *= 1.-abs(u)**2/.035
        z[beyond] = np.nan
        return SimpleNamespace(stop_index=np.where(beyond, 0, -1), final_mm=np.column_stack([z.real, z.imag]))


def frame(cam, power, *, energy=300000., step=.002):
    pitch = wavelength_nm(energy)/(len(power)*step)
    return screen.expose(cam, [(energy, 1., power)], pitch_nm=pitch, current_pa=100., exposure_ms=50., seed=301)


class ScreenTransferTests(unittest.TestCase):
    def test_frozen_corrector_uses_full_polar_pencils_and_honours_clear_band(self):
        tracer = PencilTracer(stop=.044)
        tracer.hexes = np.ones((2, 7))
        tracer.receipt["calibration"].update(fixed_image_insert=True, image_corrector={"installed": True})
        camera = screen.transfer(tracer, tracer.receipt)
        meta = camera.receipt["receiver_transfer"]
        self.assertEqual(camera.samples.shape[:2], (3, 48))
        self.assertLess(meta["held_error_mm"], 1.e-9)
        self.assertGreaterEqual(meta["max_u_mrad"], 43.)
        self.assertLessEqual(meta["max_u_mrad"], 44.)
        image, events, stats = frame(camera, np.ones((8, 8))/64.)
        self.assertEqual(stats["counts"]["detected"], image.sum())
        self.assertEqual(stats["counts"]["unresolved"], 0)

    def test_screen_uses_terminal_bore_and_current_deflection(self):
        tracer = PencilTracer(length=60., rotate=np.pi/2)
        cam = screen.transfer(tracer, tracer.receipt)
        self.assertIsNone(tracer.receipt["geometry"]["pixels"])
        self.assertEqual(cam.receipt["geometry"]["outer_mm"], 40.)
        self.assertEqual(cam.receipt["geometry"]["pitch_um"], 20000./2048)
        self.assertTrue(cam.receipt["receiver_transfer"]["numerical_bins"])
        power = np.zeros((128, 128))
        power[64, 79] = .7  # 30 mrad
        power[64, 114] = .2  # 100 mrad, physically blocked
        image, events, stats = frame(cam, power, energy=300002.)
        self.assertEqual(audit_camera(image, events, stats), stats["audit"])
        self.assertAlmostEqual(stats["probability"]["unresolved"], .1)
        self.assertAlmostEqual(stats["probability"]["blocked"], .2)
        self.assertAlmostEqual(stats["probability"]["detected"], .7)
        self.assertEqual(stats["receiver"], "flu_screen")
        x, y = (np.average((np.arange(2048)+.5-1024)*20./2048, weights=image.sum(axis=i))
                for i in (0, 1))
        self.assertAlmostEqual(x, 0., delta=1.e-4)
        self.assertAlmostEqual(y, 60.01*.03, delta=1.e-4)

    def test_camera_uses_native_pitch_and_does_not_inflate_missing_flux(self):
        tracer = PencilTracer("camera", rotate=0.)
        cam = screen.transfer(tracer, tracer.receipt)
        self.assertEqual(cam.receipt["geometry"], tracer.receipt["geometry"])
        p = np.zeros((128, 128))
        p[64, 64] = .3
        p[64, 94] = .4  # hits outside 2 mm half-width
        p[64, 124] = .2
        image, events, stats = frame(cam, p)
        self.assertEqual(audit_camera(image, events, stats), stats["audit"])
        self.assertEqual(image.shape, (64, 64))
        for key, prob in dict(missed=.4, unresolved=.1, detected=.3, blocked=.2).items():
            self.assertAlmostEqual(stats["probability"][key], prob)

    def test_unsupported_fold_is_left_out_of_the_exposure(self):
        tracer = PencilTracer("camera", stop=.2, fold=True)
        cam = screen.transfer(tracer, tracer.receipt)
        self.assertLess(cam.receipt["receiver_transfer"]["max_u_mrad"], 110.)
        p = np.zeros((128, 128))
        p[64, 64] = .7
        p[64, 124] = .3
        _, _, stats = frame(cam, p)
        self.assertAlmostEqual(stats["probability"]["unresolved"], .3)
        self.assertAlmostEqual(stats["channels"][0]["beyond_calibrated_band"], .3)
        self.assertAlmostEqual(stats["probability"]["blocked"], 0.)

    def test_refuse_wrong_plane_multipoles_or_corrupt_pencils(self):
        tracer = PencilTracer()
        info = tracer.receipt
        cam = screen.transfer(tracer, info)
        cam.samples[0, 3, 2] += .1
        with self.assertRaisesRegex(ValueError, "transfer changed"):
            frame(cam, np.ones((4, 4))/16.)
        for change in (dict(mode="imaging"), dict(detector="camera"), dict(detector_z_mm=3000.)):
            with self.assertRaises(ValueError):
                screen.transfer(tracer, dict(info, calibration=dict(info["calibration"], **change)))
        tracer.hexes = np.ones((2, 7))
        with self.assertRaises(ValueError):
            screen.transfer(tracer, info)
        tracer.hexes = None
        tracer.radii[-1] = 60.
        with self.assertRaises(ValueError):
            screen.transfer(tracer, info)
