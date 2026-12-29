"""Optical identity and native integer export checks."""
import csv
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tifffile

from temsim.fem.tem_scan import BINS, LABELS
from tools.nanoprobe_total_field import tem_scan_export as writer


class ScanIdentityTests(unittest.TestCase):
    def setUp(self):
        energy = np.linspace(300000., 300002., BINS)
        weights = np.arange(1., BINS+1.)
        weights /= weights.sum()
        cal = dict(chromatic_trim=True, image_corrector={"test": 1}, energy_ev=300000.55,
                   currents_a=dict(IL=1.0))
        self.audit = dict(incident_landings_sha256="rays", field_sha256="field",
                          sample=2*BINS, specimen_pA=1., energy_eV=energy.tolist(),
                          mass=weights.tolist(), new=dict(calibration=cal))
        self.meta = dict(source_sha256="rays", field_sha256="field",
                         specimen_rays=2*BINS, current_pa=1., exposure_ms=1.,
                         channels=[dict(energy_eV=e, current_uA=w*1.e-6)
                                   for e, w in zip(energy, weights, strict=True)],
                         projection=dict(imaging=dict(calibration=dict(cal))))

    def test_mismatched_source_or_camera_drive(self):
        self.assertEqual(writer.match(self.meta, self.audit), 0.)
        with self.assertRaisesRegex(ValueError, "beam"):
            writer.match(dict(self.meta, source_sha256="different"), self.audit)
        self.meta["projection"]["imaging"]["calibration"]["currents_a"] = dict(IL=1.0001)
        with self.assertRaisesRegex(ValueError, "drives"):
            writer.match(self.meta, self.audit)

    def test_physical_marker_and_joint_winding_identity(self):
        active = self.meta["projection"]["imaging"]["calibration"]
        active.pop("chromatic_trim")
        active.update(physical_objective=True,image_corrector=dict(
            joint_sha256="solved",cartridge_A={"ring":4.}))
        with self.assertRaisesRegex(ValueError, "drives"):
            writer.match(self.meta, self.audit)
        self.audit["new"]["calibration"] = dict(active)
        self.assertEqual(writer.match(self.meta,self.audit),0.)
        active["image_corrector"] = dict(active["image_corrector"],cartridge_A={"ring":4.5})
        with self.assertRaisesRegex(ValueError, "drives"):
            writer.match(self.meta,self.audit)
        active["image_corrector"] = dict(active["image_corrector"],joint_sha256=None)
        self.audit["new"]["calibration"] = dict(active)
        with self.assertRaisesRegex(ValueError, "drives"):
            writer.match(self.meta,self.audit)

    def test_different_energy_or_mass(self):
        for key, delta in (("energy_eV", .001), ("current_uA", 1.e-9)):
            first = self.meta["channels"][0]
            old = first[key]
            first[key] += delta
            with self.assertRaisesRegex(ValueError, "partitions"):
                writer.match(self.meta, self.audit)
            first[key] = old

    def test_native_tiff_and_csv_roundtrip(self):
        def shot(i):
            return dict(shift_nm=[0., 0.], shift_px=[0, 0], seed=i,
                        counts=dict.fromkeys(LABELS, i))

        self.meta.update(frames=[shot(0), shot(1)], vacuum=[shot(2), shot(3)],
                         diffraction=shot(4), blank_diffraction=shot(5))
        data = np.arange(96, dtype=np.uint32).reshape(6, 4, 4)**3
        frames = dict(si=data[:2], vacuum=data[2:4], diffraction=data[4], blank_diffraction=data[5])
        with tempfile.TemporaryDirectory() as folder, patch.object(
                writer, "verify_scan", return_value=(self.meta, frames)):
            dest = Path(folder)
            (dest/"scan.json").write_text(json.dumps(self.meta), encoding="utf8")
            result = writer.export(dest, self.audit)
            for k, expected in frames.items():
                path = dest/(k+".tif")
                np.testing.assert_array_equal(tifffile.imread(path), expected)
                self.assertEqual(result["files"][path.name]["detected"], expected.sum())
            with (dest/"exposures.csv").open(encoding="utf8") as stream:
                rows = list(csv.DictReader(stream))
            self.assertEqual([int(row["seed"]) for row in rows], list(range(6)))
            with self.assertRaises(FileExistsError):
                writer.export(dest, self.audit)
