"""The physical image continues the same specimen wave through a signed projector."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import column_receiver as receiver
from temsim.fem.column_imaging import ImageObserver, transfer
from temsim.fem.ronchi_records import write_json
from tests.fem.test_column_specimen import illumination


class ImageRelay:
    """A signed, rotated paraxial test relay with a finite bore and pupil."""

    def __init__(self, aperture=.04):
        self.radii = np.array([2.])
        self.sample_bz_t = 0.
        self.aperture = aperture
        self.receipt = dict(geometry=dict(detector="camera", detector_z_mm=100., active_shape="square",
                                          pixels=256, pitch_um=5., outer_mm=.64, inner_mm=0.),
                            calibration=dict(mode="imaging", a=-100000., energy_ev=300000.,
                                             rotation_rad=np.pi/2, detector="camera"),
                            validation=dict(status="PASS", a_norm=100000., b_norm_mm=0.),
                            reference="normal", illumination_mode="nano_probe",
                            field={"version": 1}, incident_sha256="field", incident_landings_sha256="arrivals")

    def trace(self, states, energy, *, canonical, keep):
        assert canonical and keep == 0
        x, y, u, v = states.T
        z = (x+1j*y)*(-100000j)
        return SimpleNamespace(stop_index=np.where(np.hypot(u, v) > self.aperture, 0, -1),
                               final_mm=np.column_stack([z.real, z.imag]))


class ColumnImageTests(unittest.TestCase):
    def test_imaging_after_diffraction_uses_identical_foil_and_scan(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        rays = illumination()
        beam = dict(illumination=dict(mode="nano_probe", reference="normal", mesh_lock="lock"),
                    field_sha256="field", landings_sha256="arrivals", emitted=1000, sample=len(rays["end"]),
                    sample_nA=.6)
        relay = ImageRelay()
        receipt = dict(relay.receipt, specimen_rays=beam["sample"])
        archive = root/"paths.npz"
        np.savez(archive, **receiver.capture(relay, receipt))
        receipt["path_sha256"] = receiver.digest(archive)
        write_json(root/"projection.json", receipt)
        samples = [receiver.settings("vacuum"), receiver.settings("amorphous_carbon", 4., 714)]
        self.enterContext(patch.object(receiver, "validate_active_fem_profile"))
        self.enterContext(patch("temsim.fem.projector.trial_trace", return_value=(beam, rays)))
        self.enterContext(patch("temsim.fem.illumination_mesh.verify_inputs", return_value="lock"))
        self.enterContext(patch("temsim.fem.projector.solve_projector", side_effect=AssertionError))
        frames = []
        for sample in samples:
            folder = root/sample["specimen"]
            scan = (.35, 0.)
            receiver.acquire(folder, {}, root, root, sample, scan_nm=scan)
            record, frame = receiver.read(folder, receipt, sample, scan_nm=scan)
            self.assertEqual(record["mode"], "imaging")
            self.assertEqual(record["magnification"], 100000.)
            self.assertIsNone(record["length_mm"])
            self.assertEqual(record["pitch_um"], 5.)
            self.assertEqual(record["frame"]["stats"]["counts"]["detected"], frame.sum())
            frames.append(frame)
            with self.assertRaises(ValueError):
                receiver.read(folder, receipt, sample)
            with self.assertRaises(ValueError):
                receiver.read(folder, receipt, sample, receiver="flu_screen", scan_nm=scan)
        # Rotation +90 degrees combined with a negative signed magnification.
        x, y = (np.average((np.arange(256)-127.5)*5., weights=frames[0].sum(axis=i)) for i in (0, 1))
        self.assertAlmostEqual(x, 0., delta=.3)
        self.assertAlmostEqual(y, -35., delta=1.)
        self.assertFalse(np.array_equal(*frames))
        from temsim.fem.column_specimen import prepare
        direct = root/"diffraction"
        direct.mkdir()
        wave = prepare(direct, rays, **samples[1], scan_nm=scan)
        self.assertEqual(wave["positions_sha256"], record["wave"]["positions_sha256"])
        self.assertEqual(wave["groups"], record["wave"]["groups"])

    def test_second_surface_measures_its_local_scale_without_changing_focus(self):
        relay = ImageRelay()
        receipt = relay.receipt
        receipt["reference_plane"] = "flu_screen"
        receipt["calibration"].update(detector="flu_screen", a=50000., rotation_rad=0.)
        receipt["validation"]["a_norm"] = 50000.
        plane = transfer(relay, receipt)
        local = plane.receipt["receiver_transfer"]
        self.assertAlmostEqual(local["local_a"], 100000.)
        self.assertAlmostEqual(local["local_rotation_rad"], -np.pi/2)
        self.assertLess(local["field_error_nm"], 1.e-9)
        self.assertEqual(plane.receipt["calibration"], receipt["calibration"])
        self.assertEqual(receipt["calibration"]["a"], 50000.)

    def test_unresolved_pupil_or_mutated_transfer_is_rejected(self):
        relay = ImageRelay(aperture=.005)
        with self.assertRaisesRegex(ValueError, "coherent pupil"):
            transfer(relay, relay.receipt)
        relay.aperture = .04
        plane = transfer(relay, relay.receipt)
        plane.samples[0, 0, 0] += 1.
        with self.assertRaisesRegex(ValueError, "transfer changed"):
            ImageObserver(plane, 0.)
