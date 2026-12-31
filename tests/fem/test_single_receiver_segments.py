"""A held FEM column may reuse physical fields without reusing another launch."""
from contextlib import ExitStack
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from temsim import single_ray_segments
from temsim.fem import single_receiver as single
from tests.fem.test_single_receiver import _drift


class SingleReceiverSegmentTests(TestCase):
    def test_incident_is_private_and_failed_replacement_cannot_leak(self):
        profile = {"solution_sha256": "fem"}
        report = {"illumination": {"foil_diameter_um": 100.}}
        launch = dict(x_nm=.2, y_nm=0., energy_ev=.3, polar_deg=.1, azimuth_deg=0.)
        with ExitStack() as scope:
            scope.enter_context(single_ray_segments.segment_session())
            scope.enter_context(patch.object(single, "input_file"))
            scope.enter_context(patch("temsim.calculation_manifest.solver_source_identity", return_value="v1"))
            solve = scope.enter_context(patch("temsim.fem.symmetry.trial_fields"))
            trace = scope.enter_context(patch("temsim.fem.single_electron.trace_electrons"))
            trace.side_effect = lambda *a, **k: [(np.zeros((2, 3)), dict(specimen_slope_xy=[0., 0.]))]

            def sample(expected):
                reused = []
                xyz, info = single._incident(single_ray_segments.current(), profile, report, "p", launch, reused)
                self.assertEqual(reused, expected)
                self.assertEqual(xyz[-1, 0], 0.)
                self.assertEqual(info["specimen_slope_xy"], [0., 0.])
                xyz[-1, 0] += .001
                info["specimen_slope_xy"][1] += .02

            sample([])
            sample(["gun", "illumination"])
            launch["x_nm"] = .23
            sample(["illumination_fields"])
            self.assertEqual(trace.call_count, 2)
            self.assertEqual(solve.call_count, 1)
            report["illumination"]["foil_diameter_um"] = 90.
            solve.side_effect = ValueError("invalid field")
            with self.assertRaisesRegex(ValueError, "invalid field"):
                sample([])
            solve.side_effect = None
            report["illumination"]["foil_diameter_um"] = 100.
            sample([])
            self.assertEqual(trace.call_count, 3)
            self.assertEqual(solve.call_count, 3)

    def test_held_fields_reuse_only_with_unchanged_drive_geometry_and_mesh(self):
        receipt = dict(field=dict(transfer_fem=dict(test=True)), geometry=dict(stops=[]))
        held = dict(detector="camera", currents_a={"P2": 1.})
        with (
            single_ray_segments.segment_session(),
            patch("temsim.fem.projector_mesh.verify_receipt") as verify,
            patch.object(single, "_projector", return_value=_drift()) as solve,
        ):
            session = single_ray_segments.current()
            session.illumination_key = b"incident"

            def relay(expected):
                reused = []
                single._relay(session, {}, {}, receipt, held, "camera", None, reused)
                self.assertEqual(reused, expected)

            relay([])
            relay(["projector_fields"])
            held["currents_a"]["P2"] = 1.01
            relay([])
            receipt["geometry"]["stops"] = [{"radius_mm": .01}]
            relay([])
            verify.side_effect = ValueError("invalid mesh")
            with self.assertRaisesRegex(ValueError, "invalid mesh"):
                relay([])
            self.assertEqual(solve.call_count, 3)
            self.assertEqual(verify.call_count, 5)
