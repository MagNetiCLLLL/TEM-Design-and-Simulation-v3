"""Single launches must use the physical hit mask and the current column identity."""
import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from temsim.fem import single_receiver as single
from temsim.fem.projector_field import ProjectorField
from temsim.fem.projector_geometry import ProjectorGeometry
from temsim.fem.projector_transport import ProjectorTransport


def _drift():
    geo = ProjectorGeometry(0., "camera", 8., 0., 3., 128,
                            ((0., 8., 2., "wall"), (3., 3.1, 1., "projection_chamber_dpa_aperture")),
                            (("camera", 8.), ("df", 6.)))
    z = np.linspace(0., 8., 513)
    r = np.arange(6.)
    field = ProjectorField(z, ("OL",), np.zeros((len(z), 1)), np.ones(1), {}, r,
                           np.zeros((len(z), len(r), 1)))
    tracer = ProjectorTransport(field, geo, {"OL": 1.})
    tracer.obs = np.arange(len(tracer.z))
    return tracer


def _launch(tracer, slope):
    return single._transport(tracer, np.array([0., 0., slope, 0.]), 300000.)


class SingleReceiverTests(unittest.TestCase):
    def test_contact_on_aperture_face_and_liner_inside_a_drift(self):
        tracer = _drift()
        path, outcome, part = _launch(tracer, .4)
        self.assertEqual((outcome, part), ("intercepted", "projection_chamber_dpa_aperture"))
        np.testing.assert_allclose(path[-1], [1.2, 0., 3.])
        path, outcome, part = _launch(tracer, .3)
        self.assertEqual((outcome, part), ("intercepted", "wall"))
        np.testing.assert_allclose(path[-1], [2., 0., 2./.3])
        self.assertTrue((np.diff(path[:, 2]) > 0.).all())

    def test_annular_receiver_at_its_own_z_without_refocusing(self):
        tracer = _drift()
        direct, status, part = _launch(tracer, .1)
        self.assertEqual((status, part), ("detected", "camera"))
        np.testing.assert_allclose(direct[-1], [.8, 0., 8.])
        geo = replace(tracer.geometry, detector="df", detector_z_mm=6., inner_mm=.7, outer_mm=1.5,
                      stops=((0., 6., 2., "wall"), tracer.geometry.stops[1]))
        single._change_receiver(tracer, geo)
        tracer.obs = np.arange(len(tracer.z))
        path, status, part = _launch(tracer, .1)
        self.assertEqual((status, part), ("missed", "df"))
        np.testing.assert_allclose(path[-1], [.6, 0., 6.])
        np.testing.assert_array_equal(path[:-1], direct[:len(path)-1])
        path, status, part = _launch(tracer, .2)
        self.assertEqual((status, part), ("detected", "df"))
        np.testing.assert_allclose(path[-1], [1.2, 0., 6.])

    def test_reject_detached_illumination_and_projection_before_emission(self):
        context = dict(profile="profile", trial="trial", illumination="nano_probe",
                       mode="imaging", projection="projection")
        plan = dict(mode="nano_probe")
        report = dict(illumination=plan, field_sha256="active", landings_sha256="launch")
        receipt = dict(reference="scope", incident_sha256="active", incident_landings_sha256="launch",
                       illumination_mode="nano_probe")
        for edits, mode in ((dict(incident_sha256="old"), "imaging"),
                            (dict(incident_landings_sha256="old"), "imaging"), ({}, "diffraction")):
            with (
                self.subTest(edits=edits, mode=mode),
                patch.object(single, "load_profile", side_effect=[{}, plan, dict(receipt, **edits)]) as load,
                patch.object(single, "freeze_projection", return_value=dict(mode=mode)),
                patch.object(single, "trial_trace", return_value=(report, {})),
                patch("temsim.fem.relay.reference", return_value="scope"),
                patch("pathlib.Path.is_file", return_value=True),
                patch.object(single, "trace_electron") as trace,
            ):
                with self.assertRaisesRegex(ValueError, "no longer bound"):
                    single.trace_fem(context, {})
                trace.assert_not_called()
                self.assertEqual(load.call_count, 3)

    def test_carbon_direct_beam_keeps_exact_angle_and_band_loss_is_not_a_hit(self):
        state = np.array([0., 0., .009123, -.007123])
        specimen = dict(thickness_nm=4., seed=731)
        with patch("temsim.fem.amorphous.CarbonFilm") as model:
            film = model.return_value
            film.pixels, film.width_nm = 128, 2.
            film.antialias_mrad.return_value = (50., 55.)
            film.propagate.side_effect = lambda wave, energy: wave
            slopes = single._carbon(state, 300000., specimen, 3)
            np.testing.assert_allclose(slopes, state[2:], atol=1.e-15)
            film.propagate.side_effect = lambda wave, energy: wave*.01
            self.assertIsNone(single._carbon(state, 300000., specimen, 3))
            model.assert_called_with(512, .012, thickness_nm=4., seed=731)

    def test_blocked_gun_does_not_emit_a_second_electron_at_the_specimen(self):
        launch = dict(x_nm=.2, y_nm=0., energy_ev=.3, polar_deg=.1, azimuth_deg=0.)
        context = dict(profile="profile", illumination="nano_probe", receiver="camera",
                       specimen=single.settings("amorphous_carbon", 3., 24))
        receipt = dict(incident_sha256="beam", geometry=dict(planes_mm=dict(camera=3000.)))
        xyz = np.array([[0., 0., 0.], [1., 0., 24.]])
        info = dict(field_sha256="beam", outcome="intercepted", component="gun_aperture")
        with (
            patch.object(single, "load_profile", return_value={}),
            patch.object(single, "_inputs", return_value=({}, None, receipt, dict(mode="imaging"))),
            patch.object(single, "trace_electron", return_value=(xyz, info)),
            patch.object(single, "_markers", return_value=[]),
            patch.object(single, "_carbon") as carbon,
            patch.object(single, "_projector") as projector,
        ):
            result, meta = single.trace_fem(context, launch)
        np.testing.assert_array_equal(result, xyz)
        self.assertFalse(meta["sample_reached"])
        self.assertEqual(meta["component"], "gun_aperture")
        self.assertEqual(meta["outcome"], "intercepted")
        carbon.assert_not_called()
        projector.assert_not_called()

    def test_hold_currents_and_both_inserted_plates(self):
        held = dict(mode="imaging", detector="camera", model="linear", currents_a={"OL": -11.95})
        receipt = dict(geometry=dict(stops=[dict(key="objective_aperture", radius_mm=.05),
                                            dict(key="selected_area_aperture", radius_mm=.015)]))
        with patch.object(single, "solve_projector", return_value=(_drift(), {})) as solve:
            single._projector({}, {}, receipt, held, "camera", None)
        self.assertIs(solve.call_args.kwargs["held_projection"], held)
        self.assertEqual(solve.call_args.kwargs["objective_um"], 100.)
        self.assertEqual(solve.call_args.kwargs["selected_area_um"], 30.)
