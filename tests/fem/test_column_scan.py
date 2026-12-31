"""Independent AC commands and fixed-projection exposure accounting."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import c, elementary_charge

from temsim.fem import column_scan as scan
from temsim.fem.column_receiver import settings


class ColumnScanTests(unittest.TestCase):
    def test_two_stations_in_drift_give_the_commanded_shift_and_zero_tilt(self):
        # Uniform field over one mm per station. The remaining distances
        # from their midpoints to the object are 2.5 mm and 1.5 mm.
        fields = np.zeros((3, 4, 2))
        fields[0, :2] = fields[1, 2:] = np.eye(2)
        energy = 300000.
        gain = .001*c/np.sqrt(energy*(energy+2*scan.REST_EV))
        matrix = scan.response(np.arange(4.), np.zeros(3), fields, energy)
        expected = gain*np.array([[0., 2.5e6, 0., 1.5e6], [-2.5e6, 0., -1.5e6, 0.],
                                  [0., 1., 0., 1.], [-1., 0., -1., 0.]])
        np.testing.assert_allclose(matrix, expected)
        command = scan.drive({"response": matrix}, .04, -.03)
        np.testing.assert_allclose(command["shift_nm"], [.04, -.03], atol=1.e-12)
        np.testing.assert_allclose(command["tilt_rad"], 0., atol=1.e-15)
        np.testing.assert_allclose(command["current_A"][:2], -np.array(command["current_A"][2:]))
        with self.assertRaises(ValueError):
            scan.drive({"response": np.ones((4, 4))}, .04, -.03)

    def test_raster_centre_and_bounds(self):
        grid = scan.raster(nx=2, ny=3, step_nm=.1, y_nm=.25)
        np.testing.assert_allclose(grid["x"], [-.05, .05])
        np.testing.assert_allclose(grid["y"], [.15, .25, .35])
        for invalid in (dict(step_nm=0.), dict(nx=0), dict(dwell_us=np.inf), dict(x_nm=.91, y_nm=.5)):
            with self.assertRaises(ValueError):
                scan.raster(**invalid)

    def test_scan_uses_the_same_receiver_sample_and_operator_at_every_point(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        projection, output = root/"projection", root/"scan"
        projection.mkdir()
        (projection/"paths.npz").write_bytes(b"projection")
        sha = scan.digest(projection/"paths.npz")
        receipt = dict(path_sha256=sha, incident_sha256="field", incident_landings_sha256="beam",
                       calibration=dict(mode="imaging"), geometry=dict(detector="camera"))
        scan.write_json(projection/"projection.json", receipt)
        beam = dict(field_sha256="field", landings_sha256="beam")
        cal = dict(channels=list(scan.CHANNELS), field_sha256="field", response=np.eye(4).tolist())
        grid = scan.raster(nx=2, ny=2, step_nm=.05)
        foil = settings("amorphous_carbon", thickness_nm=3., seed=42)

        def exposure(folder, profile, illumination, bound, specimen, *, receiver, scan_nm, exposure_ms, shot_seed):
            self.assertEqual(bound, projection)
            self.assertEqual(specimen, foil)
            self.assertEqual(receiver, "df")
            folder.mkdir()
            counts = dict(incident=10, detected=7, missed=2, blocked=0, unresolved=1)
            stats = dict(seed=shot_seed, exposure_ms=exposure_ms, counts=counts,
                         detected_pA=7*elementary_charge*1.e15/exposure_ms)
            record = dict(detector=receiver, specimen=specimen, projection_sha256=sha, landings_sha256="beam",
                          field_sha256="field", wave=dict(scan_nm=scan_nm, positions_sha256="same"),
                          frame=dict(stats=stats, recount=dict(status="PASS", counts=counts)))
            scan.write_json(folder/"observation.json", record)
            return record

        with patch("temsim.fem.projector.trial_trace", return_value=(beam, {})), \
                patch.object(scan, "calibration", return_value=cal), \
                patch("temsim.fem.column_receiver.acquire", side_effect=exposure), \
                patch("temsim.fem.projector.solve_projector", side_effect=AssertionError):
            result = scan.acquire_scan(output, {}, root, projection, foil, "df", grid, projection_sha256=sha)
        self.assertEqual(scan.read_scan(output, receipt, foil, "df", grid), result)
        self.assertEqual(len(result["points"]), 4)
        self.assertEqual(len({p["seed"] for p in result["points"]}), 4)
        self.assertEqual(result["mode"], "imaging")
        with self.assertRaises(ValueError):
            scan.read_scan(output, receipt, foil, "camera", grid)
        with self.assertRaises(ValueError):
            scan.read_scan(output, receipt, settings("vacuum"), "df", grid)
        with (output/"point-0000"/"observation.json").open("a") as stream:
            stream.write(" ")
        with self.assertRaises(ValueError):
            scan.read_scan(output, receipt, foil, "df", grid)
