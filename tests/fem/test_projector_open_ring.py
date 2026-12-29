"""An independent current-weighted error from matched finite camera trajectories."""
from unittest import TestCase
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory
from hashlib import sha256
import json

import numpy as np

from tools.nanoprobe_total_field.projector_open_ring import audit, directions, measure


class OpenRingCheck(TestCase):
    def setUp(self):
        self.cal = dict(energy_ev=300000., k0_per_mm=1., a=-100000., rotation_rad=.38,
                        mode="imaging", detector="camera", target=100000, detector_z_mm=3586.65,
                        intermediate_planes=dict(images=[{}]*4))
        ids = np.array([14, 23, 17, 5, 33])
        weight = 1.e-6*np.array([1., 3., 2., 7., 0.])
        x = np.array([1., -1., .5, .3, .8])*1.e-9
        y = np.array([-.2, .1, .2, -.3, -.4])*1.e-9
        tx = np.tan(np.array([30.249, 29.80, 30., 29.749, 30.])*1.e-3)
        states = np.column_stack((x, y, tx, np.zeros(len(ids))))
        energy = 300000.+np.array([-.5, .25, -.1, .21, .6])
        self.rays = dict(ray_ids=ids, end=states, current_uA=weight, energy_eV=energy)
        offset = np.array([3., 4j, 20., 7., 1000.])
        xy = ((x+1j*y)*1000.+offset*1.e-9)*self.cal["a"]*np.exp(1j*self.cal["rotation_rad"])
        xy[2] = np.nan
        idx = np.array([1, 4, 3, 0, 2])
        self.paths = dict(all_ids=ids[idx], current_uA=weight[idx], all_hit=(ids[idx] != 17),
                          final_mm=np.column_stack((xy.real, xy.imag))[idx], z_mm=np.array([1599.2, 3586.65]))

    def test_signed_rotation_join_mechanical_angle_and_hit_weights(self):
        result = measure(self.rays, self.paths, self.cal)
        ring = result["ring"]
        self.assertEqual(ring["rays"], 2)
        self.assertEqual(ring["incident_rays"], 3)
        self.assertAlmostEqual(ring["current_pA"], 4.)
        self.assertAlmostEqual(ring["incident_current_pA"], 6.)
        self.assertAlmostEqual(ring["mean_eV"], 300000.0625)
        self.assertAlmostEqual(ring["effective_rays"], 1.6)
        self.assertAlmostEqual(ring["rms_pm"], np.sqrt((9.+3.*16.)/4.))
        self.assertAlmostEqual(ring["radius50_pm"], 4.)
        self.assertAlmostEqual(result["all_hits"]["rms_pm"], np.sqrt((9.+3.*16.+7.*49.)/11.))
        self.assertEqual([row["rays"] for row in ring["by_energy"]], [1, 0, 0, 1])

    def test_vector_potential_is_only_an_angle_diagnostic(self):
        states = self.rays["end"]
        states[0, 1] = 3.e-9
        mechanical, canonical = directions(states, self.rays["energy_eV"], self.cal)
        self.assertAlmostEqual(mechanical[0], 30.249)
        self.assertGreater(canonical[0], 30.25)
        actual = measure(self.rays, self.paths, self.cal)["ring"]
        self.assertEqual(actual["rays"], 2)
        self.assertEqual(actual["canonical_membership_changes"], 1)

    def test_mismatched_id_or_current_or_missing_ring(self):
        for key in ("all_ids", "current_uA"):
            bad = self.paths[key].copy()
            bad[0] += 1
            with self.assertRaisesRegex(ValueError, "weights"):
                measure(self.rays, {**self.paths, key: bad}, self.cal)
        self.rays["end"][:, 2] = 0.
        with self.assertRaisesRegex(ValueError, "No positive-current"):
            measure(self.rays, self.paths, self.cal)

    def test_changed_sample_or_camera_data_break_the_link(self):
        source = dict(landings_sha256="rays", field_sha256="model", sample=5, sample_z_mm=1599.2)
        with TemporaryDirectory() as tmp, patch(
                "tools.nanoprobe_total_field.projector_open_ring.trial_trace", return_value=(source, self.rays)):
            path = Path(tmp)
            archive = path/"paths.npz"
            np.savez(archive, **self.paths)
            record = dict(incident_sha256="model", incident_landings_sha256="rays",
                          path_sha256=sha256(archive.read_bytes()).hexdigest(), validation=dict(status="PASS"),
                          energy_source="Individual specimen arrival energies", specimen_rays=5,
                          calibration=self.cal, detector_rays=4, detector_pA=11.)
            (path/"projection.json").write_text(json.dumps(record), encoding="utf8")
            self.assertEqual(audit(path, path)["ring"]["rays"], 2)
            source["landings_sha256"] = "other"
            with self.assertRaisesRegex(ValueError, "matching"):
                audit(path, path)
            source["landings_sha256"] = "rays"
            archive.write_bytes(b"wrong paths")
            with self.assertRaisesRegex(ValueError, "matching"):
                audit(path, path)
