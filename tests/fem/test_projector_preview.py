"""Representative live paths and fixed-transfer diffraction survey reuse."""
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.diffraction_survey import survey
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projection_state import freeze_projection
from temsim.fem.projector_geometry import projector_geometry
from temsim.fem.projector_preview import load_live_preview, publish_live_preview
from temsim.fem.projector_session import local_basis
from temsim.fem.projector_transport import ProjectorTransport
from temsim.fem.ray_paths import FEMRayPaths
from temsim.fem.relay import reference
from tests.fem.test_projector_transport import uniform_field


class ProjectorPreviewTests(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.cal = dict(mode="diffraction", detector="haadf", target=50., energy_ev=300000.,
                        currents_a=dict(OL=1., DL=-1., IL=2., P1=-3., P2=4.))
        self.data = dict(held_projector=True, validation=dict(status="PASS"), geometry={},
                         projection_family="wide", calibration=self.cal)

    def test_preview_matches_full_projector_and_rejects_stale_inputs(self):
        profile = load_profile(default_fem_profile())
        g = projector_geometry(profile, "haadf")
        tracer = ProjectorTransport(uniform_field(g, .04), g, {"OL": 1.})
        inputs = np.zeros((81, 4))
        inputs[:, 2] = np.linspace(0., .014, len(inputs))
        energies = np.linspace(299999., 300001., len(inputs))
        full = tracer.trace(inputs, energies, keep=64, check_turns=True)
        ids = np.arange(64)
        upstream = FEMRayPaths(np.array([0., g.sample_z_mm]), np.zeros((64, 2, 2)), ids, np.full(64, 3))
        report = dict(field_sha256="field", landings_sha256="input", illumination=dict(mode="micro_probe"))
        self.data.update(reference=reference(profile), incident_sha256="field",
                         incident_landings_sha256="input", illumination_mode="micro_probe", geometry=g.summary())
        expected = freeze_projection(self.data)
        folder = self.folder / "preview"
        with redirect_stdout(StringIO()) as output:
            publish_live_preview(folder, tracer, self.data, ids, inputs[:64], energies[:64])
        self.assertIn("LIVE_PREVIEW_READY", output.getvalue())

        def read():
            return load_live_preview(folder, profile, report, upstream, "diffraction", "haadf", 50., expected=expected)

        with patch("temsim.fem.projector_preview.verify_receipt") as verify:
            data, paths = read()
            verify.assert_called_once()
            self.assertTrue(data["preview_only"])
            self.assertNotIn("preview_only", self.data)
            self.assertNotIn("detector_rays", data)
            self.assertEqual(full.xy_mm.tobytes(), paths.xy_mm.tobytes())
            np.testing.assert_array_equal(full.hit[:64], paths.groups == 4)
            report["landings_sha256"] = "other"
            with self.assertRaises(ValueError):
                read()
            report["landings_sha256"] = "input"
            expected["currents_a"]["P2"] = -4.
            with self.assertRaises(ValueError):
                read()
            (folder / "preview.npz").write_bytes(b"truncated")
            with self.assertRaises(ValueError):
                read()

    def test_preview_failure_is_nonfatal_and_produces_no_ready_marker(self):
        folder = self.folder / "preview"
        self.data.update(incident_landings_sha256="input")
        with redirect_stdout(StringIO()) as output, patch.object(
                ProjectorTransport, "trace", side_effect=ValueError("unavailable")):
            publish_live_preview(folder, ProjectorTransport, self.data, np.arange(4), np.zeros((4, 4)), 300000.)
        self.assertFalse(folder.exists())
        self.assertNotIn("LIVE_PREVIEW_READY", output.getvalue())

    @patch("temsim.fem.diffraction_survey.validate_diffraction")
    def test_new_cones_and_angles_use_only_current_requested_ring_statistics(self, validate):
        calls = []
        g = SimpleNamespace(outer_mm=20., summary=lambda: {})

        def trace(states, energy, **kwargs):
            calls.append(len(states))
            points = states[:, 2:]*50.
            return SimpleNamespace(final_mm=points, hit=np.max(abs(points), axis=1) <= 20.,
                                   stop_index=np.full(len(states), -1), stop_z_mm=np.zeros(len(states)))

        a = np.arange(3.)
        tracer = SimpleNamespace(field_samples=(a, a, a), hexes=a, z=a, radii=np.ones(2), owners=a,
                                 geometry=g, trace=trace)
        self.cal.update(diffraction_zoom=dict(target_rotation_deg=0., rotation_deg=0.))
        self.data.update(illumination_alpha95_mrad=.52, illumination_d95_nm=2.)

        def run():
            calls.clear()
            return survey(tracer, self.data), sum(calls)

        with patch("temsim.calculation_manifest.solver_source_identity", return_value="test"):
            with local_basis(self.folder):
                first, initial = run()
                self.assertEqual(first["bundles"][0]["rays"], 20*9*9)
                self.assertEqual(first["bundles"][0]["hits"], 20*9*9)
                self.assertLess(initial, 20*len(first["rings"]) + 20*9*9*len(first["bundles"]))
                self.data.update(illumination_alpha95_mrad=.48, illumination_d95_nm=3.)
                reused, count = run()
                self.assertLess(count, initial)
            fresh, cold = run()
            self.assertEqual(fresh, reused)
            self.assertGreater(cold, count)

            # Exercise the uncompressed Cartesian product as a reference,
            # including identical copies of the zero-angle cone.
            original = np.unique

            def expanded(keys, **kwargs):
                if kwargs.get("return_inverse"):
                    return keys, np.arange(len(keys)), np.arange(len(keys))
                return original(keys, **kwargs)

            with patch("numpy.unique", expanded):
                expanded_report, full_count = run()
            self.assertEqual(expanded_report, fresh)
            self.assertGreater(full_count, cold)
            with local_basis(self.folder):
                tracer.hexes = a + .01
                self.assertEqual(run(), (fresh, cold))
                self.cal["currents_a"]["DL"] *= 2.
                self.assertEqual(run(), (fresh, cold))
