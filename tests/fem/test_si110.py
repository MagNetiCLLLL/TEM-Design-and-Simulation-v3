"""Si [110] detector coordinates, source averaging and archive validation."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import si110
from temsim.fem.diffraction import wavelength_nm
from tools.nanoprobe_total_field.abtem_probe_check import _si110


class SiliconImageTests(unittest.TestCase):
    def test_illumination_worker_checks_the_measured_arrivals(self):
        import hashlib
        from temsim.fem.profiles import default_fem_profile, load_profile
        from temsim.fem.relay import reference
        from tools.nanoprobe_total_field.si110_image import trial_trace
        profile = load_profile(default_fem_profile())
        with TemporaryDirectory() as folder:
            folder = Path(folder)
            path = folder / "landings.npz"
            np.savez(path, end=np.zeros((3, 4)), current_uA=np.full(3, 1.e-5))
            plan = dict(reference=reference(profile), field_sha256="test", geometry="installed",
                        mode="nano_probe", foil_diameter_um=60.)
            record = dict(sample=3, sample_nA=.03, field_sha256="test", illumination=plan,
                          landings_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
            report = folder / "result.json"
            report.write_text(json.dumps(record), encoding="utf-8")
            current, rays = trial_trace(folder, profile)
            self.assertEqual(current["variant"], "illumination")
            self.assertAlmostEqual(rays["current_uA"].sum(), 3.e-5)
            for change in (dict(sample_nA=.06), dict(field_sha256="other"), dict(landings_sha256="stale")):
                report.write_text(json.dumps(record | change), encoding="utf-8")
                with self.assertRaises(ValueError):
                    trial_trace(folder, profile)

    def test_multislice_resolves_the_columns_on_x_and_preserves_exit_flux(self):
        import abtem

        n, pitch, energy = 400, .004, 300_000.
        q = np.fft.fftshift(np.fft.fftfreq(n, pitch))
        pupil = (np.hypot(q[:, None], q)*wavelength_nm(energy) <= np.sin(.03)).astype(complex)
        atoms, half_A = _si110(n*pitch*10.)
        offsets = np.array([-half_A, 0., half_A])/10.
        with abtem.config.set({"fft": "numpy", "device": "cpu", "diagnostics.progress_bar": False}):
            potential = abtem.Potential(
                atoms, gpts=(n, n), slice_thickness=(atoms.cell[2, 2]/4.,)*4,
                parametrization="lobato", projection="infinite", periodic=False, device="cpu").build(lazy=False)
            signal, flux = si110._scan_mode(pupil, energy, potential, pitch, offsets, (60., 120.))
            with self.assertRaisesRegex(ValueError, "antialias"):
                si110._scan_mode(pupil, energy, potential, pitch, offsets, (60., 200.))
        self.assertEqual(signal.shape, (3, 3))
        self.assertGreater(flux[0], .98)
        self.assertLessEqual(flux[1], 1.001)
        self.assertGreater(min(signal[1, 0], signal[1, 2]), max(signal[1, 1], signal[::2].max()))
        self.assertTrue(np.all((signal > 0) & (signal < 1)))

    def test_translations_follow_scan_plus_residual_without_wrapping(self):
        raster = np.arange(49).reshape(7, 7)/50.
        residuals = np.array([[.01, 0.], [0., -.01]])
        out = si110._average(raster, 2, residuals, np.array([.75, .25]), .01)
        np.testing.assert_allclose(out, .75*raster[2:5, 3:6] + .25*raster[1:4, 2:5])
        with self.assertRaisesRegex(ValueError, "enlarge"):
            si110._average(raster, 2, 3*residuals, np.array([.75, .25]), .01)

    def test_energy_modes_are_mixed_by_absolute_current_after_detection(self):
        # Two equally populated pencils carry unequal currents.
        u, v = np.mgrid[-9:10, -9:10]
        slopes = np.column_stack((u.ravel(), v.ravel()))*.002
        end = np.tile(np.column_stack((np.zeros_like(slopes), slopes)), (2, 1))
        rays = dict(end=end, ray_ids=np.arange(len(end)), axial_field_T=0.,
                    energy_eV=np.repeat([200_000., 300_000.], len(slopes)),
                    current_uA=np.repeat([1.e-5, 3.e-5], len(slopes))/len(slopes))

        def detector(pupil, energy, potential, pitch, offsets, angles):
            image = np.full((len(offsets), len(offsets)), .001)
            mid = len(offsets)//2
            image[mid, [mid-4, mid+4]] = .002 if energy < 250_000 else .006
            return image, [.99, 1.]

        with patch.object(si110, "_scan_mode", side_effect=detector):
            x, y, image, meta = si110.run_image(rays, _si110, samples=17, bins=2, pixels=400)
        np.testing.assert_allclose(x, y)
        self.assertAlmostEqual(x[12]-x[4], meta["column_separation_nm"])
        np.testing.assert_allclose(image[8, [4, 8, 12]], [.005, .001, .005])
        self.assertAlmostEqual(meta["sample_pA"], 40.)
        self.assertTrue(meta["nominal_columns_both_local_maxima"])
        self.assertAlmostEqual(meta["midpoint_dip_relative_to_weaker_column"], .8)
        np.testing.assert_allclose([r["current_fraction"] for r in meta["modes"]], [.25, .75])
        json.dumps(meta, allow_nan=False)

    def test_archive_requires_schema_ordered_axes_and_detector_fractions(self):
        meta = dict(schema=si110.SCHEMA, beam="[110]")
        data = dict(metadata_json=json.dumps(meta), x_nm=np.arange(4), y_nm=np.arange(3),
                    signal_fraction=np.arange(12).reshape(3, 4)/12.)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scan.npz"
            np.savez(path, **data)
            x, y, signal, loaded = si110.load_image(path)
            self.assertEqual(loaded, meta)
            np.testing.assert_array_equal(x, data["x_nm"])
            np.testing.assert_array_equal(y, data["y_nm"])
            np.testing.assert_array_equal(signal, data["signal_fraction"])
            for bad in (dict(metadata_json='{"schema":"unrelated"}'), dict(x_nm=np.arange(4)[::-1]),
                        dict(y_nm=[0., 0., 1.]), dict(signal_fraction=signal.T),
                        dict(signal_fraction=signal*2.), dict(signal_fraction=signal*np.nan)):
                with self.subTest(field=next(iter(bad))):
                    np.savez(path, **(data | bad))
                    with self.assertRaises(ValueError):
                        si110.load_image(path)
