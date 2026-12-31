"""Measured-pupil Ronchigram controls and independent checks of native camera records."""

from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import tifffile

from temsim.fem import ronchigram as rc
from temsim.fem import ronchi_records as records
from temsim.fem.amorphous import CarbonFilm
from temsim.fem.diffraction import wavelength_nm
from temsim.fem.ronchi_camera import Camera


def mode(n=128):
    """Compact pupil with a nontrivial initial phase and unequal source weights."""
    y, x = np.mgrid[:n, :n]-n//2
    iy, ix = np.nonzero(x*x+y*y <= 16**2)
    a = np.exp(-(x[iy, ix]**2+y[iy, ix]**2)/80.+.04j*x[iy, ix])
    return (300000., .75, iy, ix, a/np.linalg.norm(a),
            np.array([[.01, -.02], [.1, .03]]), np.array([.2, .8]))


class RonchiWaveTests(unittest.TestCase):
    def test_phase_sign_rotation_and_translation_do_not_modify_vacuum_intensity(self):
        n, pitch = 128, .01
        source = mode(n)
        energy, _, iy, ix, a, _, _ = source
        q = ((ix-n//2)+1j*(iy-n//2))/(n*pitch)
        strength = np.zeros((n, n))
        strength[iy, ix] = abs(a)**2
        for focus, c12, phi in ((0., 0., 0.), (-8., 0., 0.), (0., 4., 0.), (5., -2., 45.), (0., 4., 90.)):
            wave = rc.incident(n, pitch, source, defocus_nm=focus, astig_nm=c12, phi_deg=phi,
                               shift=(.02, -.01))
            # Evaluate C12 by rotating the azimuth, independently of the Cartesian basis.
            chi = np.pi*wavelength_nm(energy)*abs(q)**2*(focus+c12*np.cos(2.*(np.angle(q)-np.deg2rad(phi))))
            expected = a*np.exp(-1j*chi-2j*np.pi*(q.real*.02-q.imag*.01))
            spectrum = np.fft.fftshift(np.fft.fft2(np.fft.ifftshift(wave), norm="ortho"))
            np.testing.assert_allclose(spectrum[iy, ix], expected, atol=1.e-13, rtol=1.e-12)
            np.testing.assert_allclose(rc.diffraction(wave), strength, atol=1.e-15, rtol=1.e-12)

    def test_elastic_interference_precedes_source_averaging(self):
        n, pitch = 128, .01
        source = mode(n)
        energy, _, _, _, _, offsets, weights = source
        film = CarbonFilm(n, pitch, thickness_nm=2.)
        settings = [dict(defocus_nm=0., astig_nm=0.), dict(defocus_nm=8., astig_nm=3., phi_deg=32.)]
        (vacuum, focused, perturbed), diagnostics = rc.propagate(film, source, n, pitch, settings)
        self.assertLess(diagnostics["vacuum_l1"], 1.e-12)
        self.assertGreater(abs(vacuum-focused).sum(), 1.e-3)
        self.assertGreater(abs(perturbed-focused).sum(), 1.e-3)
        self.assertTrue(.98 < focused.sum() < 1.)
        exits = [film.propagate(rc.incident(n, pitch, source, shift=d), energy) for d in offsets]
        intensities = [abs(np.fft.fftshift(np.fft.fft2(w, norm="ortho")))**2 for w in exits]
        expected = np.average(intensities, axis=0, weights=weights)
        np.testing.assert_allclose(focused, expected, atol=1.e-14, rtol=1.e-11)
        wrong = rc.diffraction(np.average(exits, axis=0, weights=weights))
        self.assertGreater(abs(focused-wrong).sum(), .01)

    def test_unequal_energy_groups_preserve_absolute_current_and_reject_aliasing(self):
        n = 128
        _, _, iy, ix, a, _, _ = mode(n)
        offsets = np.array([[.01, -.02], [.1, .03], [.08, -.05], [-.04, .02]])
        weights = np.array([.2, .45, .1, .25])
        rays = dict(current_uA=np.array([.25, .75]))
        metrics = dict(max_phase_step_rad=.01)

        def synthetic(_rays, *, mode_callback, **_options):
            for e, current in zip((299999., 300001.), rays["current_uA"], strict=True):
                pupil = np.zeros((n, n), complex)
                pupil[iy, ix] = a*np.sqrt(current)
                mode_callback(pupil, dict(current_uA=current, energy_eV=e), offsets, weights)
            return metrics, None

        with patch.object(rc, "reconstruct", synthetic):
            launch = dict(pixels=n, pitch_nm=.01, bins=2, nodes=4)
            measured, _ = rc.quadrature(rays, **launch)
            self.assertEqual([m[1] for m in measured], [.25, .75])
            for group in measured:
                np.testing.assert_allclose(group[4], a, atol=1.e-14)
                np.testing.assert_allclose(group[6] @ group[5], weights @ offsets, atol=1.e-14)
            metrics["max_phase_step_rad"] = np.pi
            with self.assertRaisesRegex(ValueError, "undersampled"):
                rc.quadrature(rays, **launch)

    def test_sampling_and_flux_guards(self):
        n, pitch = 128, .01
        film = CarbonFilm(n, pitch, thickness_nm=1.)
        source = list(mode(n))
        settings = [dict(defocus_nm=0., astig_nm=0.)]
        with self.assertRaisesRegex(ValueError, "footprint"):
            rc.propagate(film, source, n, pitch, [dict(defocus_nm=0., astig_nm=100.)])
        source[4] = source[4]*2.
        with self.assertRaisesRegex(ValueError, "unit-flux"):
            rc.incident(n, pitch, source)
        # A single plane wave fills the periodic box and cannot represent an isolated probe.
        source[2:5] = np.array([n//2]), np.array([n//2]), np.ones(1, complex)
        with self.assertRaisesRegex(ValueError, "boundary"):
            rc.propagate(film, source, n, pitch, settings)
        source[3] = np.array([n-1])
        with self.assertRaisesRegex(ValueError, "clips"):
            rc.propagate(film, source, n, pitch, settings)


class RonchiRecordTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        u = np.linspace(0., .08, 12)
        pencil = np.column_stack((u, 300.*u, 0.*u))
        receipt = dict(incident_landings_sha256="source", geometry=dict(pixels=32, pitch_um=100., detector="camera"),
                       calibration=dict(mode="diffraction", camera_length_mm=300.),
                       validation=dict(status="PASS"))
        self.camera = Camera(receipt, 1., np.array([299998., 300002.]), np.stack([pencil]*2))
        self.report = dict(landings_sha256="source", field_sha256="field", sample_nA=.001,
                           emitted=100, sample=80, illumination=dict(mode="nano_probe", mesh_lock="fixed"))
        film = self.root/"carbon.npy"
        np.save(film, np.array([[.12, .34, .56]]))
        path = self.root/"angular-1.npy"
        power = np.zeros((2, 32, 32))
        power[0, 16, 16] = 1.
        power[1, 16, 16] = .75
        np.save(path, power)
        self.wave = dict(schema="temsim-ronchi-wave-v1", film=dict(pitch_nm=.05),
                         positions_sha256=rc.digest(film), mesh="fixed",
                         field_sha256="field", landings_sha256="source",
                         pupil=dict(axial_field_T=1., sample_pA=1.),
                         settings=[dict(vacuum=True), dict(defocus_nm=0., astig_nm=0.)],
                         channels=[dict(file=path.name, energy_eV=300000., fraction=1., sha256=rc.digest(path))])
        records.write_json(self.root/"wave.json", self.wave)

    def acquire(self):
        with redirect_stdout(StringIO()):
            return records.acquire(self.root, self.wave, self.report, self.camera, exposure_ms=10., seed=42)

    def test_unresolved_angular_flux_is_not_added_back_to_pixels(self):
        self.acquire()
        wave, receipt = records.read_exposure(self.root, self.report)
        self.assertEqual(wave, self.wave)
        for frame, missing in zip(receipt["frames"], (0., .25), strict=True):
            image = records.load_frame(self.root, frame)
            self.assertEqual(image.dtype.kind, "i")
            self.assertEqual(int(image.sum()), frame["stats"]["counts"]["detected"])
            self.assertAlmostEqual(frame["stats"]["probability"]["unresolved"], missing)
            self.assertAlmostEqual(frame["stats"]["probability"]["detected"], 1.-missing)
        for change in (dict(landings_sha256="other"), dict(illumination={"mesh_lock": "other"}),
                       dict(sample_nA=.002), dict(emitted=99), dict(sample=79)):
            with self.assertRaises(ValueError):
                records.read_exposure(self.root, dict(self.report, **change))
        manifest = self.root/"exposures.json"
        receipt["frames"][1]["setting"]["defocus_nm"] = 10.
        manifest.write_text(json.dumps(receipt), encoding="utf-8")
        with self.assertRaises(ValueError):
            records.read_exposure(self.root, self.report)

    def test_corrupted_carbon_and_angular_arrays_are_rejected(self):
        with self.assertRaises(ValueError):
            records.acquire(self.root, dict(self.wave, settings=[]), self.report, self.camera,
                            exposure_ms=10., seed=42)
        np.save(self.root/"angular-1.npy", np.zeros((2, 32, 32)))
        with self.assertRaisesRegex(ValueError, "Angular probabilities"):
            list(rc.channels(self.root, self.wave, 1))
        np.save(self.root/"carbon.npy", np.ones((3, 3)))
        with self.assertRaisesRegex(ValueError, "film"):
            self.acquire()

    def test_landing_ledger_and_tiff_are_independently_checked(self):
        frame = self.acquire()["frames"][1]
        raw, archive = self.root/"camera-01.tif", self.root/"camera-01.npz"
        original = raw.read_bytes()
        pixels = tifffile.imread(raw)
        pixels[0, 0] += 1
        tifffile.imwrite(raw, pixels)
        with self.assertRaises(ValueError):
            records.load_frame(self.root, frame)
        with self.assertRaises(ValueError):
            records.load_frame(self.root, dict(frame, tif_sha256=rc.digest(raw)))
        raw.write_bytes(original)
        with np.load(archive, allow_pickle=False) as data:
            altered = dict(data)
        altered["multiplicity"][0] += 1
        np.savez_compressed(archive, **altered)
        with self.assertRaises(ValueError):
            records.load_frame(self.root, dict(frame, event_sha256=rc.digest(archive)))

    def test_sixfold_rim_in_vacuum_does_not_imply_a_specimen_signal(self):
        y, x = np.ogrid[-63.5:64, -63.5:64]
        ref = np.rint(2.e5*(1.+.04*np.cos(6.*np.arctan2(y, x)))).astype(int)
        camera = dict(geometry=dict(pitch_um=30.), calibration=dict(camera_length_mm=30.))
        result = records.diagnostics(ref.copy(), ref, camera)
        self.assertAlmostEqual(result["raw_sixfold_25_30"], .04, delta=.002)
        self.assertAlmostEqual(result["ratio_sixfold_25_30"], 0.)
        self.assertEqual(result["rms_fraction_25_mrad"], 0.)
        result = records.diagnostics(ref, ref, camera)
        self.assertIsNone(result["rms_fraction_25_mrad"])

    def test_display_uses_native_pixels_and_masks_unreliable_vacuum(self):
        image = np.arange(32**2, dtype=np.int64).reshape(32, 32)
        vacuum = np.full_like(image, 100)
        vacuum[0, :3] = [0, 24, 25]
        before = image.copy(), vacuum.copy()
        raw, radius = records.view_data(image, vacuum, self.camera.receipt)
        ratio, second = records.view_data(image, vacuum, self.camera.receipt, relative=True)
        self.assertEqual(radius, second)
        self.assertEqual(raw.dtype, image.dtype)
        self.assertTrue(np.isnan(ratio[0, :2]).all())
        self.assertEqual(ratio[0, 2], image[0, 2]/25.)
        np.testing.assert_array_equal(raw, before[0])
        np.testing.assert_array_equal(vacuum, before[1])
        np.testing.assert_array_equal(image, before[0])
        self.assertEqual(records.caption(dict(vacuum=True)), "Vacuum")
        self.assertIn("C12", records.caption(dict(defocus_nm=1., astig_nm=2., phi_deg=45.)))
