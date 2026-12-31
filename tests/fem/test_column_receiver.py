"""A column observation belongs to a single incident beam, projection and specimen."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import column_receiver as receiver
from temsim.fem.ronchi_records import write_json
from tests.fem.test_column_specimen import illumination
from tests.fem.test_screen_transfer import PencilTracer


class ColumnReceiverTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(redirect_stdout(StringIO()))
        self.rays = illumination()
        self.beam = dict(illumination=dict(mode="nano_probe", reference="normal", mesh_lock="lock"),
                         field_sha256="field", landings_sha256="arrivals", emitted=1000,
                         sample=len(self.rays["end"]), sample_nA=.6)
        tracer = PencilTracer(detector="camera")
        tracer.sample_bz_t = 0.
        self.receipt = dict(tracer.receipt, illumination_mode="nano_probe", reference="normal",
                            incident_sha256="field", incident_landings_sha256="arrivals",
                            specimen_rays=self.beam["sample"], field={"version": 3})
        self.receipt["validation"]["b_norm_mm"] = tracer.length
        path = self.root/"paths.npz"
        np.savez(path, **receiver.capture(tracer, self.receipt))
        self.receipt["path_sha256"] = receiver.digest(path)
        write_json(self.root/"projection.json", self.receipt)

    def test_bound_transfer_never_replaces_active_lenses_or_arrivals(self):
        plane = receiver._bound_plane(self.root, self.receipt, self.beam)
        self.assertEqual(plane.receipt["geometry"], self.receipt["geometry"])
        for change in [dict(incident_landings_sha256="other"), dict(field={"version": 4}),
                       dict(path_sha256="other"), dict(illumination_mode="micro_probe"),
                       dict(calibration=dict(self.receipt["calibration"], camera_length_mm=300.))]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                receiver._bound_plane(self.root, dict(self.receipt, **change), self.beam)

    def test_one_exposure_matches_only_the_specimen_and_projection_that_produced_it(self):
        foil = receiver.settings("amorphous_carbon", 1.)
        folder = self.root/"frame"
        with patch.object(receiver, "validate_active_fem_profile"), \
                patch("temsim.fem.projector.trial_trace", return_value=(self.beam, self.rays)), \
                patch("temsim.fem.illumination_mesh.verify_inputs", return_value="lock"), \
                patch("temsim.fem.ronchi_camera.calibrate", side_effect=AssertionError):
            receiver.acquire(folder, {}, self.root, self.root, foil)
        record, image = receiver.read(folder, self.receipt, foil)
        self.assertEqual(image.sum(), record["frame"]["stats"]["counts"]["detected"])
        self.assertGreater(image.sum(), 0)
        self.assertEqual(list(folder.glob("*.tif")), [folder/"camera.tif"])
        for other in (receiver.settings("vacuum"), dict(foil, seed=12), dict(foil, thickness_nm=2.)):
            with self.assertRaises(ValueError):
                receiver.read(folder, self.receipt, other)
        with self.assertRaises(ValueError):
            receiver.read(folder, dict(self.receipt, path_sha256="other"), foil)
        (folder/"carbon.npy").write_bytes(b"changed")
        with self.assertRaises(ValueError):
            receiver.read(folder, self.receipt, foil)
