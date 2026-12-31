"""FEM column diffraction uses only the inserted specimen and the current pupil."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import column_specimen as cs


def illumination():
    # Antipodal arrivals at a point focus, 30 mrad incident cone.
    k = np.arange(384)
    z = np.sqrt((k+.5)/len(k))*np.exp(1j*k*np.pi*(np.sqrt(5.)-1.))
    z = np.r_[z, -z]
    uv = np.column_stack((z.real, z.imag))
    return dict(entrance=np.column_stack((np.zeros_like(uv), .00012*uv)),
                end=np.column_stack((np.zeros_like(uv), .03*uv)), axial_field_T=0.,
                current_uA=np.full(len(z), 6.e-4/len(z)), energy_eV=np.full(len(z), 300000.))


class ColumnSpecimenTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.rays = illumination()

    def run_plane(self, name, specimen, seed=731):
        root = self.folder/name
        root.mkdir()
        data = cs.prepare(root, self.rays, specimen=specimen, thickness_nm=1., seed=seed, pixels=192)
        data = json.loads(json.dumps(data, allow_nan=False))
        [(energy, weight, mass)] = cs.channels(root, data)
        self.assertAlmostEqual(energy, 300000.)
        self.assertAlmostEqual(weight, 1.)
        self.assertAlmostEqual(data["sample_pA"], 600.)
        return data, mass.copy()

    def test_retracting_foil_restores_unscattered_pupil(self):
        with patch.object(cs, "CarbonFilm", side_effect=AssertionError):
            direct, vacuum = self.run_plane("initial", "vacuum")
        self.assertIsNone(direct["film"])
        self.assertFalse((self.folder/"initial"/"carbon.npy").exists())
        self.assertAlmostEqual(vacuum.sum(), 1., places=12)
        inserted, diffracted = self.run_plane("in", "amorphous_carbon")
        self.assertEqual(inserted["film"]["thickness_nm"], 1.)
        self.assertTrue(.98 < diffracted.sum() < 1.)
        self.assertGreater(diffracted[vacuum == 0.].sum(), 1.e-5)
        self.assertGreater(abs(diffracted-vacuum).sum(), .001)
        _, retracted = self.run_plane("out", "vacuum")
        np.testing.assert_array_equal(retracted, vacuum)

    def test_wave_retry_preserves_atoms_and_rejects_persistent_gain(self):
        def intensity(mode, pixels, pitch_nm, film):
            self.assertAlmostEqual(pixels*pitch_nm, 192*.012)
            power = np.zeros((pixels, pixels))
            power[pixels//2, pixels//2] = 1.000005 if pixels == 192 else .99997
            return power, 0.

        with patch.object(cs, "_intensity", side_effect=intensity):
            row = cs.prepare(self.folder, self.rays, specimen="amorphous_carbon", thickness_nm=1.,
                             pixels=192, refine_on_gain=True)
        self.assertEqual(row["sampling_retry"]["pixels"], 192)
        self.assertEqual(row["pixels"], 384)
        self.assertEqual(row["film"]["positions_sha256"],
                         cs.CarbonFilm(192, .012, thickness_nm=1.).summary()["positions_sha256"])
        self.assertAlmostEqual(next(cs.channels(self.folder, row))[2].sum(), .99997)
        with patch.object(cs, "_intensity", return_value=(np.array([[1.000005]]), 0.)), \
                self.assertRaisesRegex(ValueError, "exit flux"):
            cs.prepare(self.folder, self.rays, specimen="amorphous_carbon", thickness_nm=1.,
                       pixels=192, refine_on_gain=True)

    def test_same_atom_positions_for_repeat_exposures(self):
        first, a = self.run_plane("a", "amorphous_carbon")
        repeat, b = self.run_plane("b", "amorphous_carbon")
        changed, c = self.run_plane("c", "amorphous_carbon", seed=735)
        self.assertEqual(first["positions_sha256"], repeat["positions_sha256"])
        np.testing.assert_allclose(a, b, rtol=1.e-11, atol=1.e-14)
        self.assertNotEqual(first["positions_sha256"], changed["positions_sha256"])
        self.assertGreater(abs(a-c).sum(), .001)

    def test_stale_material_current_and_angular_files_rejected(self):
        data, _ = self.run_plane("foil", "amorphous_carbon")
        root = self.folder/"foil"
        for change in (dict(seed=42), dict(sample_pA=5.), dict(specimen="vacuum"),
                       dict(thickness_nm=.25), dict(groups=[])):
            with self.assertRaises(ValueError):
                list(cs.channels(root, dict(data, **change)))
        for path in (root/"carbon.npy", root/data["groups"][0]["file"]):
            original = path.read_bytes()
            path.write_bytes(original+b"x")
            with self.assertRaises(ValueError):
                list(cs.channels(root, data))
            path.write_bytes(original)

    def test_invalid_or_undersampled_foil_cannot_fall_back_to_a_vacuum_image(self):
        for bad in (dict(specimen="unknown"), dict(specimen="amorphous_carbon", thickness_nm=0.),
                    dict(specimen="amorphous_carbon", seed=-1)):
            with self.assertRaises(ValueError):
                cs.prepare(self.folder, self.rays, **bad)
        with self.assertRaisesRegex(ValueError, "clips the incident pupil"):
            cs.prepare(self.folder, self.rays, specimen="amorphous_carbon", pixels=128, pitch_nm=.024)
