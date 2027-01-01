"""Current containment, terminal accounting and full-population DPA checks."""
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import coil_beam_diameter as beam


class BeamDiameterTests(unittest.TestCase):
    def test_weighted_centroid_and_exact_current_boundaries(self):
        # Symmetric pairs leave the centroid at (6, -7). The last zero-weight
        # sample must affect neither the centroid nor D100.
        xy = np.array([[6., -7.], [7., -7.], [5., -7.], [6., -4.], [6., -10.],
                       [10., -4.], [2., -10.], [99., 0.]])
        weights = np.array([1000, 450, 450, 49, 49, 1, 1, 0])
        result = beam.diameters(xy, weights)
        self.assertEqual(result["centroid_mm"], [6., -7.])
        self.assertEqual([result[k] for k in beam.DIAMETERS], [0., 2., 6., 10.])

    def test_current_uses_original_weights_even_when_truncated(self):
        summary = dict(count=4, detectors={"camera": 2}, specimen_current_pa=8.e6,
                       detector_current_pa={"camera": 4.e6})
        camera = SimpleNamespace(key="camera", z_mm=6., outer_width_mm=10.,
                                 inner_diameter_mm=0., geometry="square")
        rows = dict(weight=np.array([.1, .2, .3, .4]),
                    sample=np.array([[0.], [np.nan], [0.], [0.]]),
                    terminal_mm=np.array([[3., 0., 6.], [0., 0., 1.], [-1., 0., 6.], [0., 0., 5.]]),
                    component=np.array(["camera", "C2", "camera", "wall"]))
        result = beam.camera_result(rows, summary, camera, 10.)
        self.assertAlmostEqual(result["centroid_mm"][0], 0.)
        self.assertAlmostEqual(result["d50_mm"], 2.)
        self.assertAlmostEqual(result["d95_mm"], 6.)
        self.assertAlmostEqual(result["camera_ua"], 4.)
        self.assertAlmostEqual(result["specimen_ua"], 8.)
        for xyz in ([9., 0., 6.], [0., 0., 5.], [0., 0., np.nan]):
            rows["terminal_mm"][0] = xyz
            with self.assertRaisesRegex(ValueError, "outside"):
                beam.camera_result(rows, summary, camera, 10.)
        rows["terminal_mm"][0] = [0., 0., 6.]
        summary["detector_current_pa"]["camera"] = 8.e6
        with self.assertRaisesRegex(ValueError, "current disagrees"):
            beam.camera_result(rows, summary, camera, 10.)

    def test_no_empty_or_invalid_population(self):
        for weights in ([0., 0.], [1., -1.], [np.nan, 1.], [1.]):
            with self.assertRaises(ValueError):
                beam.diameters(np.zeros((2, 2)), weights)
        with self.assertRaises(ValueError):
            beam.diameters([[0., np.inf]], [1.])

    def test_dpa_uses_matched_full_replay_only(self):
        margin = dict(key=beam.DPA, kind="aperture", radius_mm=6., z_mm=2587.,
                      sampled_clearance_mm=4.5, id=2)
        replay = dict(all_incident=True, replayed=3, max_endpoint_difference_mm=0.,
                      camera_survivor_margins=[margin])
        key = dict(illumination="nano_probe", mesh={}, request_sha256="job", electrons_sha256="full")
        summary = dict(key, mode="imaging", specimen=3)
        audit = dict(key, projection="imaging",
                     active=dict(projection=dict(specimen=3, camera=2, replay=replay)))
        args = audit, summary, SimpleNamespace(radius_mm=6., z_mm=2586.9), .2, np.array([1, 2])
        self.assertEqual(beam.dpa_envelope(*args)["sampled_axis_diameter_mm"], 3.)
        with patch.dict(replay, all_incident=False):
            self.assertIsNone(beam.dpa_envelope(*args))
        for row, change in [(audit, {"electrons_sha256": "other"}), (replay, {"replayed": 2}),
                            (replay, {"max_endpoint_difference_mm": np.nan}), (margin, {"id": 5}), (margin, {"z_mm": 2590.}),
                            (margin, {"sampled_clearance_mm": -1.})]:
            with patch.dict(row, change), self.assertRaises(ValueError):
                beam.dpa_envelope(*args)

    def test_require_both_complete_calibrations_with_matching_geometry(self):
        def fake(path):
            dia = 9. if path.parent.name == "before" else 8.
            return path.name, dict(mesh="shared"), dict.fromkeys(beam.DIAMETERS, dia) | dict(
                dpa=None, camera_ua=14.)

        a, b = ([Path(folder)/case for case in beam.CASES] for folder in ("before", "after"))
        with patch.object(beam, "capture", side_effect=fake):
            self.assertEqual(beam.compare(a, b)["runs"]["nano-imaging"]["change_mm"]["d95_mm"], -1.)
            for wrong in (b[1:], b+[b[-1]]):
                with self.assertRaises(ValueError):
                    beam.compare(a, wrong)
        rows = [fake(p) for p in a+b]
        rows[-1][1]["mesh"] = "different"
        with patch.object(beam, "capture", side_effect=rows), self.assertRaisesRegex(ValueError, "Mesh"):
            beam.compare(a, b)
