"""Spectrum and absolute-current checks for the default Normal wave reconstruction."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import normal_default_wave as worker


class NormalDefaultWaveTests(unittest.TestCase):
    def setUp(self):
        # A round pupil at 16 energies, antipodal launches and unequal source currents.
        count = 128
        z = np.sqrt((np.arange(count)+.5)/count)*np.exp(2j*np.pi*np.arange(count)*.61803398875)
        z = np.tile(np.column_stack((z, -z)).ravel(), 16)
        uv = np.column_stack((z.real, z.imag))
        energy = np.repeat(np.linspace(-.5, .5, 16), 2*count)
        slopes = .03*uv/np.sqrt(1.-(.03*abs(z[:, None]))**2)
        positions = 1.e-9*(.01*uv+.1*energy[:, None]*uv)
        self.rays = dict(
            energy_eV=300000.+energy, current_uA=1.e-8*(1.+abs(z)),
            parent_ids=np.arange(len(z))//2, ray_ids=np.arange(len(z)),
            entrance=np.column_stack((uv*1.e-5, uv*1.e-4)), entrance_z_m=np.array(.86),
            end=np.column_stack((positions, slopes)), axial_field_T=np.array(0.))
        geom = worker.nw.geometric_spot(self.rays["end"], self.rays["current_uA"], self.rays["parent_ids"])
        self.report = dict(sample=len(z), emitted=len(z), geometric_probe=geom, sample_z_mm=1600.,
                           illumination={"geometry": worker.normal_default.DUAL_GAP},
                           field_sha256="test-field", source_sha256="test-source", source_sampling={"test": True})

    def test_missing_entrance_and_mismatched_specimen_geometry_are_rejected(self):
        rays = self.rays
        for changes in (dict(entrance_z_m=.80), dict(entrance=rays["entrance"][:-1]),
                        dict(ray_ids=rays["ray_ids"][::-1]), dict(end=rays["end"]*1.1)):
            with self.assertRaises(ValueError):
                worker._check_arrivals(rays | changes, self.report)
        del rays["entrance"]
        with self.assertRaisesRegex(ValueError, "860 mm"):
            worker._check_arrivals(rays, self.report)

    def test_wave_archive_preserves_the_arrivals_and_group_currents(self):
        # Use a small image and the physical reconstruction, including the phase fit.
        measure = worker.nw.measure

        def small_grid(rays, *, pixels, pitch, bins):
            self.assertEqual((pixels, pitch, bins), (1536, .004, 16))
            return measure(rays, pixels=192, pitch=.012, bins=bins, subcells=1)

        with TemporaryDirectory() as temp, patch.object(worker.nw, "measure", side_effect=small_grid), \
                patch.object(worker.normal_default, "verify", return_value=self.report):
            directory = Path(temp)
            np.savez_compressed(directory/"landings.npz", **self.rays)
            self.report["landings_sha256"] = worker.nw._sha(directory/"landings.npz")
            output = directory/"output"
            with redirect_stdout(StringIO()):
                row = worker.solve(directory, output, bins=16)
            self.assertEqual(row, worker.load_profile(output/"report.json"))
            self.assertEqual(row["geometry"], worker.normal_default.DUAL_GAP)
            self.assertEqual(row["wave_sha256"], worker.nw._sha(output/"wave.npz"))
            with np.load(output/"wave.npz") as data:
                self.assertEqual(int(data["modes"]), 16)
                self.assertEqual(str(data["landings_sha256"]), self.report["landings_sha256"])
                image = data["intensity_uA"]
                self.assertAlmostEqual(image.sum()*1.e6, self.rays["current_uA"].sum()*1.e6, places=8)
                spot = worker.nw._spot(data["x_nm"], image)
                for key in ("d50_nm", "d95_nm"):
                    self.assertAlmostEqual(spot[key], row["wave"][key])
            groups = row["wave"]["mode_diagnostics"]
            self.assertEqual(sum(g["arrivals"] for g in groups), self.report["sample"])
            self.assertEqual(sum(g["distinct_parents"] for g in groups), self.report["sample"]//2)
            for key in ("current_uA", "energy_eV"):
                modified = deepcopy(row["wave"])
                modified["mode_diagnostics"][0][key] *= .9
                with self.assertRaisesRegex(ValueError, "Energy group"):
                    worker._audit_modes(self.rays, modified, 16)
