"""Validate the straight FEM projector against detector and aperture definitions."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.projector_geometry import projector_geometry


class ProjectorGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())
        cls.camera = projector_geometry(cls.profile)
        cls.haadf = projector_geometry(cls.profile, "haadf")
        cls.screen = projector_geometry(cls.profile, "flu_screen")

    def test_receiver_and_lens_planes_follow_manifest(self):
        g = self.camera
        self.assertEqual(g.sample_z_mm, self.profile["specimen_upper_surface_z_mm"])
        self.assertEqual(g.lens_z_mm, {"DL": 1896.9, "IL": 2066.9, "P1": 2246.9, "P2": 2449.4})
        self.assertEqual(g.detector_z_mm, 2986.65)
        self.assertEqual(g.planes_mm["flu_screen"], 2714.15)
        self.assertEqual(self.haadf.detector_z_mm, 2594.15)
        self.assertEqual(g.pixels, 2048)
        self.assertAlmostEqual(g.summary()["pitch_um"], 28.)
        self.assertEqual(g.summary()["retracted_upstream"], ["haadf", "flu_screen", "df", "bf"])
        self.assertEqual(self.haadf.summary()["retracted_upstream"], [])
        self.assertEqual(self.screen.detector_z_mm, g.planes_mm["flu_screen"])
        self.assertEqual(self.screen.summary()["retracted_upstream"], ["haadf"])
        self.assertEqual(self.screen.summary()["active_shape"], "disk")
        self.assertIsNone(self.screen.pixels)
        json.dumps(g.summary(), allow_nan=False)

    def test_detector_edges_and_central_hole(self):
        # Active areas alone. The upstream 10 mm liner and DPA can clip sooner.
        np.testing.assert_array_equal(
            self.haadf.active([0., 1.999, 2., 11., 11.01, 0., np.nan], [0., 0., 0., 0., 0., 3., 0.]),
            [False, False, True, True, False, True, False])
        np.testing.assert_array_equal(
            self.camera.active([0., -28.672, 28.673, 0.], [0., 28.672, 0., -28.673]),
            [True, True, False, False])
        np.testing.assert_array_equal(
            self.screen.active([0., 40., 40.001, 30.], [0., 0., 0., 30.]),
            [True, True, False, False])

    def test_liner_and_dpa_are_always_present(self):
        for g in (self.camera, self.haadf, self.screen):
            np.testing.assert_allclose(g.boundaries_mm,
                                       [g.sample_z_mm, 1601.9, 1814.4, 2586.8, 2587., g.detector_z_mm])
            np.testing.assert_allclose(g.radii_mm(g.boundaries_mm), [2.5, 2.88, 10., 6., 10.])
            with self.assertRaisesRegex(ValueError, "both faces"):
                g.radii_mm(np.delete(g.boundaries_mm, -2))
            with self.assertRaisesRegex(ValueError, "increasing"):
                g.radii_mm(g.boundaries_mm[::-1])

    def test_selectable_plates_are_independent_centred_stops(self):
        g = projector_geometry(self.profile, "camera", objective_um=100., selected_area_um=200.)
        np.testing.assert_allclose(g.boundaries_mm,
                                   [g.sample_z_mm, 1600.6, 1600.8, 1601.9, 1814.4,
                                    1824.3, 1824.5, 2586.8, 2587., g.detector_z_mm])
        z = np.sort(np.r_[g.boundaries_mm, 1600.7, 1824.4, 2586.9])
        np.testing.assert_allclose(g.radii_mm(z),
                                   [2.5, .05, .05, 2.5, 2.88, 10., .1, .1, 10., 6., 6., 10.])
        self.assertEqual(len(self.camera.stops), 4)
        for invalid in (dict(objective_um=False), dict(objective_um=-10.), dict(selected_area_um=np.nan),
                        dict(selected_area_um=2001.), dict(detector="unknown")):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                projector_geometry(self.profile, **invalid)

    def test_reject_mismatch_or_gap_in_projected_vacuum_path(self):
        with self.assertRaisesRegex(ValueError, "matching"):
            projector_geometry(self.profile | {"electrode_request_sha256": "different"})
        with self.assertRaisesRegex(ValueError, "coordinates"):
            projector_geometry(self.profile | {"specimen_upper_surface_z_mm": 1599.99})
        data = load_profile(input_file(self.profile, "electrodes"))
        data["request"]["grounded_liner"].pop(-3)
        with patch("temsim.fem.projector_geometry.load_profile", return_value=data):
            with self.assertRaisesRegex(ValueError, "grounded projector liner"):
                projector_geometry(self.profile)
