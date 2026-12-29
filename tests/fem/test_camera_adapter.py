"""Mechanical shoulder and field-support checks on the Normal B camera drift."""
from dataclasses import replace
import unittest

import numpy as np

from temsim.fem.camera_adapter import START, END, STOP, adapter_manifest, camera_adapter, validate_adapter
from temsim.fem.image_column import geometry
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_transport import ProjectorTransport
from tests.fem.test_projector_transport import uniform_field


class CameraAdapterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())
        cls.original = geometry(cls.profile, "camera", 100., 400., shield=True, auxiliary=True)
        cls.adapted = camera_adapter(cls.profile, cls.original)

    def test_station_positions_liner_wall_and_upstream_stops(self):
        self.assertNotIn(STOP, self.original.stops)
        self.assertIn(STOP, self.adapted.stops)
        self.assertEqual(self.adapted.planes_mm, self.original.planes_mm)
        self.assertEqual(self.adapted.planes_mm["bf"]+.5, START)
        self.assertEqual(self.adapted.detector_z_mm, END)
        for stop in self.original.stops:
            if stop[1] <= START:
                self.assertIn(stop, self.adapted.stops)
        info = adapter_manifest()
        self.assertEqual(info["length_mm"], 112.)
        self.assertEqual(info["outer_radius_mm"], 14.75)
        with self.assertRaises(ValueError):
            camera_adapter(self.profile, self.adapted)
        with self.assertRaises(ValueError):
            camera_adapter(self.profile, replace(self.original, detector="flu_screen"))

    def test_archive_requires_matching_tube_and_transport_stop(self):
        data = dict(geometry=self.adapted.summary(), camera_adapter=adapter_manifest())
        validate_adapter(data)
        with self.assertRaises(ValueError):
            validate_adapter(dict(data, geometry=self.original.summary()))
        with self.assertRaises(ValueError):
            validate_adapter(dict(data, camera_adapter=None))

    def test_vacuum_drift_preserves_shoulder_and_physical_outlet(self):
        g = replace(self.adapted, sample_z_mm=START-100.,
                    stops=((START-100., START, 10., "grounded_liner"), STOP))
        tr = ProjectorTransport(uniform_field(g), g, {"OL": 1.})
        initial = np.zeros((3, 4))
        initial[:, 2] = np.array([12., 15., 23.])/212.
        paths = tr.trace(initial, 300000.)
        np.testing.assert_array_equal(paths.hit, [True, False, False])
        np.testing.assert_array_equal(paths.stop_index, [-1, 1, 0])
        self.assertAlmostEqual(paths.final_mm[0, 0], 12.)
        self.assertTrue(np.all(tr.radii[tr.z[:-1] < START] == 10.))
        self.assertTrue(np.all(tr.radii[tr.z[:-1] >= START] == 14.))

    def test_reject_nonzero_field_radial_fringe_and_spline_leakage(self):
        g = self.adapted
        for position in (0, -2, -7):
            field = uniform_field(g)
            i = np.searchsorted(field.z_mm, START) - 1 + position
            field.bz_t_per_a_r[i, -1, 0] = .01
            with self.assertRaisesRegex(ValueError, "field-free drift"):
                ProjectorTransport(field, g, {"OL": 1.})
        oversized = replace(g, stops=((g.sample_z_mm, END, 14., "grounded_liner"),))
        with self.assertRaisesRegex(ValueError, "Bore exceeds"):
            ProjectorTransport(uniform_field(oversized), oversized, {"OL": 1.})
