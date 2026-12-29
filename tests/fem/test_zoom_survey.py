"""Checks of the sampled angular and geometric fields in camera coordinates."""
from dataclasses import replace
import json
from types import SimpleNamespace
import unittest

import numpy as np

from temsim.fem.projector_geometry import ProjectorGeometry
from temsim.fem.projector_transport import ProjectorTransport
from temsim.fem.projector_turns import TURNED
from temsim.fem.zoom_survey import survey
from tests.fem.test_projector_transport import uniform_field
from tools.nanoprobe_total_field.zoom_pupil import measure, sweep


def camera():
    planes = (("camera", 10.), ("haadf", 8.), ("bf", 9.), ("df", 8.), ("flu_screen", 7.),
              ("diffraction_lens", 2.), ("intermediate_lens", 3.),
              ("projector_lens_1", 4.), ("projector_lens_2", 5.))
    return ProjectorGeometry(0., "camera", 10., 0., 5., 2048, ((0., 10., 8., "grounded_liner"),), planes)


def receipt(g, target=100., rotation=-105.33):
    t = np.radians(rotation)
    J = target*np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    return dict(geometry=g.summary(), validation=dict(xy_blocks=np.vstack([J.T, np.zeros((2, 2))]).tolist()),
                calibration=dict(mode="imaging", target=target, energy_ev=300000.,
                                 zoom=dict(target_rotation_deg=rotation)))


class ZoomSurveyTests(unittest.TestCase):
    def setUp(self):
        self.g = camera()
        self.tracer = SimpleNamespace(geometry=self.g, trace=self.trace)
        self.data = receipt(self.g)
        self.change = None

    def trace(self, states, energy, *, keep, check_turns):
        self.assertEqual(energy, 300000.)
        self.assertEqual(keep, 0)
        self.assertTrue(check_turns)
        px, py = states[:, :2].T
        radius = 100*np.hypot(px, py)
        ideal = 100*(px+1j*py)*np.exp(1j*np.radians(-105.33))
        hit = np.ones(len(states), bool)
        stop = np.full(len(states), -1)
        if self.change is not None:
            self.change(radius, ideal, hit, stop)
        xy = np.column_stack((ideal.real, ideal.imag)) + 10*states[:, 2:]
        xy[stop != -1] = np.nan
        return SimpleNamespace(final_mm=xy, hit=hit, stop_index=stop, stop_z_mm=np.ones(len(states)))

    def test_dense_pupil_uses_mechanical_slopes_and_only_pairs_surviving_chiefs(self):
        target = self.data["calibration"]
        expected = 10.*np.tan(.03)*1.e6/100
        result = measure(self.tracer, target, 10.)
        self.assertEqual(result["paired"], 256)
        for k in ("peak_nm", "rms_nm", "ideal_peak_nm", "ideal_rms_nm"):
            self.assertAlmostEqual(result[k], expected)
        self.assertAlmostEqual(result["angle_error_deg"], 0.)

        def intercept(radius, ideal, hit, stop):
            hit[[0, -1]] = False
            stop[[0, -1]] = 0

        self.change = intercept
        result = measure(self.tracer, target, 0.)
        self.assertEqual((result["chief_hits"], result["hits"], result["paired"]), (15, 255, 239))
        self.assertIsNone(result["radial_error_pct"])
        self.assertAlmostEqual(result["rms_nm"], expected)
        with self.assertRaises(ValueError):
            measure(self.tracer, target, -1.)

    def test_field_sweep_separates_inner_vignetting_by_radius(self):
        def intercept(radius, ideal, hit, stop):
            mask = np.isclose(radius, .25)
            hit[mask] = False
            stop[mask] = 0

        self.change = intercept
        rows = sweep(self.tracer, self.data["calibration"], 10.)
        self.assertEqual(len(rows), 12)
        self.assertEqual([r["tilt_mrad"] for r in rows[:3]], [10, 20, 30])
        for row in rows:
            self.assertEqual(row["hits"], 0 if row["radius_um"] == 2.5 else 256)

    def test_wrapped_camera_angle_sensor_limit_and_four_direction_offset(self):
        self.data["calibration"]["zoom"]["target_rotation_deg"] += 360.
        data = survey(self.tracer, self.data)
        json.dumps(data, allow_nan=False)
        self.assertAlmostEqual(data["rotation_deg"], -105.33)
        self.assertAlmostEqual(data["angle_error_deg"], 0.)
        self.assertAlmostEqual(data["magnification"], 100.)
        self.assertAlmostEqual(data["effective_diameter_um"], 100.)
        self.assertIsNone(data["first_unusable_image_radius_mm"])
        self.assertIsNone(data["first_loss_image_radius_mm"])
        self.assertEqual(data["rim_cone"]["hits"], 64)
        self.assertEqual(data["normal_cone"]["hits"], 64)
        self.assertAlmostEqual(data["normal_cone"]["max_offset_nm"], 1.e5*np.tan(.03))
        self.assertAlmostEqual(data["rim_cone"]["max_offset_nm"], 1.e5*np.tan(.001))
        self.assertLessEqual(data["chief_rays"] + data["rim_cone"]["rays"], 512)

    def test_high_tem_includes_tangencies_to_the_square_sensor(self):
        for m, band in ((50000, "SA"), (100000, "Mh")):
            data = receipt(self.g, m)
            data.update(illumination_mode="micro_probe", illumination_alpha95_mrad=.42)
            data["calibration"]["zoom"]["band"] = band

            def rotated(states, energy, **kwargs):
                adjusted = states.copy()
                adjusted[:, :2] *= m/100.
                return self.trace(adjusted, energy, **kwargs)

            def edge(radius, ideal, hit, stop):
                # Outside the acceptance only at the four rotated tangencies.
                hit[np.maximum(abs(ideal.real), abs(ideal.imag)) > 4.99] = False

            self.tracer.trace = rotated
            self.change = edge
            result = survey(self.tracer, data)
            self.assertEqual(result["azimuths"], 20)
            self.assertEqual(result["pupil_directions"], 32)
            np.testing.assert_allclose(result["clear_tilts_mrad"], [.14, .28, .42])
            self.assertAlmostEqual(result["effective_image_radius_mm"], 4.99, places=3)
            self.assertNotIn("normal_cone", result)

    def test_sa_tem_uses_only_the_measured_microprobe_cone(self):
        self.data.update(illumination_mode="micro_probe", illumination_alpha95_mrad=.44)
        self.data["calibration"]["zoom"]["band"] = "SA"
        def measured(states, *args, **kwargs):
            self.assertLessEqual(np.hypot(*states[:, 2:].T).max(), np.tan(.00044)+1.e-12)
            return self.trace(states, *args, **kwargs)
        self.tracer.trace = measured
        result = survey(self.tracer, self.data)
        self.assertEqual(result["survey_cone"]["hits"], 512)
        np.testing.assert_allclose(result["clear_tilts_mrad"], np.array([1., 2., 3.])*.44/3.)
        self.assertAlmostEqual(result["survey_cone"]["max_offset_nm"], 1.e5*np.tan(.00044))
        self.assertEqual(result["clear_diameter_um"], result["effective_diameter_um"])
        self.assertNotIn("clear_30mrad_diameter_um", result)
        self.assertNotIn("normal_cone", result)
        for bad in (0, None, True, np.nan):
            self.data["illumination_alpha95_mrad"] = bad
            with self.assertRaisesRegex(ValueError, "alpha95"):
                survey(self.tracer, self.data)

    def test_staggered_interior_slope_limits_sa_even_when_marginal_rays_pass(self):
        self.data["calibration"]["zoom"]["band"] = "SA"
        def vignette(states, *args, **kwargs):
            result = self.trace(states, *args, **kwargs)
            slope = states[:, 2]+1j*states[:, 3]
            mask = ((np.hypot(*states[:, :2].T) > .03)
                    & np.isclose(abs(slope), np.tan(.020))
                    & np.isclose(np.angle(slope), np.pi/16))
            result.hit[mask] = False
            result.stop_index[mask] = 0
            return result
        self.tracer.trace = vignette
        field = survey(self.tracer, self.data)
        self.assertEqual(field["normal_cone"]["hits"], field["normal_cone"]["rays"])
        self.assertAlmostEqual(field["effective_diameter_um"], 100.)
        self.assertAlmostEqual(field["clear_diameter_um"], 60., delta=.1)

    def test_first_failed_ring_limits_field_even_if_angles_recover(self):
        def distort(r, xy, hit, stop):
            xy[(r > .42) & (r < 1.3)] *= np.exp(1j*np.radians(-.15))
            xy[r > 1.9] *= 1.04

        self.change = distort
        result = survey(self.tracer, self.data, refinements=9)
        self.assertLessEqual(result["effective_image_radius_mm"], .42)
        self.assertGreater(result["effective_image_radius_mm"], .415)
        self.assertGreaterEqual(result["first_unusable_image_radius_mm"], .42)
        self.assertEqual(result["transmitted_image_radius_mm"], 5.)
        rim = next(r for r in result["rings"] if r["image_radius_mm"] == 2.)
        self.assertFalse(rim["usable"])
        self.assertAlmostEqual(rim["max_radial_error"], .04)
        self.assertLess(result["max_angle_error_deg"], 1.e-8)

    def test_concentration_of_loss_at_different_bores_and_misses(self):
        def lose(r, xy, hit, stop):
            hit[r > 1.] = False
            stop[(r > 1.) & (xy.real < 0.)] = 0
            stop[(r > 1.) & (xy.real > 0.) & (xy.imag < 0.)] = TURNED

        self.change = lose
        result = survey(self.tracer, self.data)
        self.assertEqual(result["transmitted_diameter_um"], result["effective_diameter_um"])
        self.assertGreater(result["transmitted_diameter_um"], 18.)
        self.assertLessEqual(result["transmitted_diameter_um"], 20.)
        loss = result["rings"][-1]
        self.assertIsNone(loss["max_radial_error"])
        self.assertEqual(loss["stops"], {"grounded_liner": 8})
        self.assertEqual([loss[k] for k in ("hits", "blocked", "turned", "missed")], [0, 8, 4, 4])
        json.dumps(result, allow_nan=False)

    def test_reversed_orientation_fails_even_if_distance_is_correct(self):
        self.data["calibration"]["zoom"]["target_rotation_deg"] += 180.
        result = survey(self.tracer, self.data)
        self.assertEqual(result["effective_diameter_um"], 0.)
        self.assertIsNone(result["max_angle_error_deg"])
        self.assertIsNone(result["rim_cone"])
        self.assertAlmostEqual(abs(result["angle_error_deg"]), 180.)

    def test_transport_identifies_physical_foil_and_object_diameter(self):
        g = replace(self.g, stops=self.g.stops + ((6., 6.1, 1.1, "objective_aperture"),))
        tracer = ProjectorTransport(uniform_field(g), g, {"OL": 1.})
        result = survey(tracer, receipt(g, target=1., rotation=0.), refinements=9)
        self.assertAlmostEqual(result["effective_diameter_um"], 2200., delta=10.)
        self.assertLess(result["clear_30mrad_diameter_um"], 1900.)
        self.assertGreater(result["clear_30mrad_diameter_um"], 1750.)
        self.assertLess(result["normal_cone"]["hits"], 64)
        row = next(r for r in result["rings"] if r["image_radius_mm"] == 2.)
        self.assertEqual(row["stops"], {"objective_aperture": 16})
        self.assertAlmostEqual(row["stop_details"][0]["z_min_mm"], 6.)

    def test_bad_reference_or_sensor_is_rejected(self):
        with self.assertRaises(ValueError):
            survey(self.tracer, self.data, azimuths=3)
        self.data["validation"]["xy_blocks"][0] = [0., 0.]
        with self.assertRaisesRegex(ValueError, "singular"):
            survey(self.tracer, self.data)
        self.data["geometry"]["outer_mm"] *= .5
        with self.assertRaisesRegex(ValueError, "camera"):
            survey(self.tracer, self.data)
