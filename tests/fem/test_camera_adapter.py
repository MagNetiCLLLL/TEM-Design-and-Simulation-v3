"""Mechanical shoulder and field-support checks on the Normal B camera drift."""
from dataclasses import replace
import unittest

import numpy as np

from temsim.fem.camera_adapter import (START, END, STOP, DPA, WIDE_STOPS, SHOULDER,
                                       adapter_manifest, camera_adapter, validate_adapter)
from temsim.fem.image_column import geometry
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_transport import ProjectorTransport
from tests.fem.test_projector_transport import uniform_field
from tools.nanoprobe_total_field.zoom_exit import intercepts, square_grid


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

    def test_tem_preserves_the_station_and_requires_the_entire_finite_exit(self):
        g = camera_adapter(self.profile, self.original, wide=True)
        self.assertEqual(g.planes_mm, self.original.planes_mm)
        self.assertEqual(g.stops[-3:], WIDE_STOPS)
        inlet = next(i for i, s in enumerate(g.stops) if s[1] == SHOULDER)
        self.assertEqual(g.stops[inlet][1:], (3080., 10., "grounded_liner"))
        self.assertEqual(g.stops[-2], (3186.8, 3187., 14., DPA))
        self.assertEqual(g.outer_mm, self.original.outer_mm)
        data = dict(geometry=g.summary(), camera_adapter=adapter_manifest(wide=True),
                    illumination_mode="micro_probe")
        validate_adapter(data)
        for i in (-1, -2, -3, inlet):
            changed = g.summary()
            changed["stops"][i]["radius_mm"] += .01
            with self.assertRaises(ValueError):
                validate_adapter(dict(data, geometry=changed))
        with self.assertRaises(ValueError):
            validate_adapter(dict(data, illumination_mode="nano_probe"))
        with self.assertRaises(ValueError):
            camera_adapter(self.profile, self.adapted, wide=True)
        with self.assertRaises(ValueError):
            camera_adapter(self.profile, replace(self.original, stops=self.original.stops[:-1]), wide=True)

    def test_screen_intercepts_the_same_tube_before_the_camera(self):
        before = geometry(self.profile, "flu_screen", 100., 400., shield=True, auxiliary=True)
        screen = camera_adapter(self.profile, before, wide=True)
        camera = camera_adapter(self.profile, self.original, wide=True)
        self.assertEqual(screen.stops[:-1], camera.stops[:-1])
        self.assertEqual(screen.stops[-1], (3187., 3314.15, 41., "camera_adapter"))
        validate_adapter(dict(geometry=screen.summary(), camera_adapter=adapter_manifest(wide=True),
                              illumination_mode="micro_probe"))

    def test_tem_exit_still_blocks_both_rims_and_checks_the_earlier_fringe(self):
        g = camera_adapter(self.profile, self.original, wide=True)
        g = replace(g, sample_z_mm=SHOULDER-10.,
                    stops=((SHOULDER-10., SHOULDER, 10., "grounded_liner"), *WIDE_STOPS))
        field = uniform_field(g)
        tr = ProjectorTransport(field, g, {"OL": 1.})
        states = np.zeros((5, 4))
        states[:, 2] = np.array([25., 32., 45., 65., 80.])/(END-g.sample_z_mm)
        paths = tr.trace(states, 300000.)
        np.testing.assert_array_equal(paths.hit, [True, False, False, False, False])
        np.testing.assert_array_equal(paths.stop_index, [-1, -1, 3, 2, 1])
        self.assertAlmostEqual(paths.stop_z_mm[3], 3186.8)
        field.bz_t_per_a_r[np.searchsorted(field.z_mm, 3170.), -1, 0] = 1.e-6
        with self.assertRaisesRegex(ValueError, "field-free drift"):
            ProjectorTransport(field, g, {"OL": 1.})

    def test_exit_audit_does_not_count_extrapolations_as_camera_hits(self):
        g = camera_adapter(self.profile, self.original, wide=True)
        z = np.array([SHOULDER-5., SHOULDER])
        projected = np.array([[10., 0.], [26., 26.], [27., 0.], [31., 0.]])
        xy = projected[:, None, :]*((z-SHOULDER)/(END-SHOULDER))[None, :, None]
        final = projected.copy()
        final[2] = np.nan
        hit = np.array([True, True, False, False])
        stops = np.array([-1, -1, 1, -1])
        weights = np.array([1., 2., 3., 4.])*1.e-6
        data = intercepts(g, z, xy, final, hit, stops, weights)
        self.assertEqual((data["stock_would_hit"], data["aim_on_chip"], data["detector"]), (1, 3, 2))
        self.assertEqual((data["lost_on_chip"], data["lost_on_chip_pA"]), (1, 3.))
        self.assertAlmostEqual(data["sensor_required_radius_mm"], np.hypot(26., 26.))
        final[1, 0] += .01
        with self.assertRaisesRegex(ValueError, "drift disagrees"):
            intercepts(g, z, xy, final, hit, stops, weights)

    def test_square_grid_checks_the_full_cone_at_corners(self):
        from types import SimpleNamespace

        def trace(states, energy, *, keep, check_turns):
            final = 100000.*states[:, :2]+states[:, 2:]
            hit = (abs(final) <= 28.672).all(axis=1)
            return SimpleNamespace(hit=hit, final_mm=final, stop_index=np.full(len(hit), -1))

        tr = SimpleNamespace(z=[0., 1.], geometry=self.original, trace=trace)
        cal = dict(target=100000., energy_ev=300000., zoom=dict(target_rotation_deg=0.))
        data = square_grid(tr, dict(calibration=cal, illumination_alpha95_mrad=.4))
        self.assertEqual(data["grid_points"], 33**2)
        self.assertEqual(data["grid_usable"], 31**2)
        self.assertEqual(data["corners_full_hits"], 0)
        self.assertEqual(data["grid_intercepted"], 0)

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
