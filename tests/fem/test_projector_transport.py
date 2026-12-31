"""Independent trajectory checks for the specimen-to-detector Hamiltonian."""

from dataclasses import replace
import unittest

import numpy as np
from scipy.constants import c

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import verify_projector
from temsim.fem.projector_calibration import calibrate
from temsim.fem.projector_field import ProjectorField, projector_field
from temsim.fem.projector_geometry import projector_geometry
from temsim.fem.projector_transport import ProjectorTransport, _flux_coefficients, _k
from temsim.physics.fei_tip_transport import REST_EV


def uniform_field(geometry, bz=0.):
    z = np.linspace(geometry.sample_z_mm, geometry.detector_z_mm, 513)
    r = np.linspace(0., 10., 11)
    axis = np.full((len(z), 1), bz)
    return ProjectorField(z, ("OL",), axis, np.ones(1), {}, r,
                          np.repeat(axis[:, None, :], len(r), axis=1))


class ProjectorTransportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())
        cls.haadf = projector_geometry(cls.profile, "haadf")

    def test_flux_and_gradient_include_the_axial_limit(self):
        # B_z = 2 + 4s - 6s² + 8s³, with s = r². Integrate B_z r dr / r².
        r = np.linspace(0., 2., 9)
        bz = 2. + 4.*r**2 - 6.*r**4 + 8.*r**6
        coeff = _flux_coefficients(r, bz[None, :])
        for x, y in [(0., 0.), (.05, -.12), (.3, .4), (.9, -1.5), (2., 0.)]:
            s = x*x + y*y
            k, dk = _k(x, y, coeff, r[1], 0, 1.)
            self.assertAlmostEqual(k, 1. + s - s**2 + s**3, places=11)
            self.assertAlmostEqual(dk, 1. - 2.*s + 3.*s**2, places=11)

    def test_grouped_rk4_matches_scalar_at_cell_boundaries_and_stops(self):
        # Nonzero radial coefficients exercise the complete cubic even
        # within the first cell. Small independent batches never speculate.
        g = replace(self.haadf, sample_z_mm=0., detector_z_mm=8., inner_mm=0.,
                    stops=((0., 4., 2., "bore"), (4., 8., .42, "plate")))
        field = uniform_field(g, .7)
        b = field.bz_t_per_a_r.copy()
        b[:, :, 0] += .01*field.radii_mm**2
        tracer = ProjectorTransport(replace(field, bz_t_per_a_r=b), g, {"OL": 1.})
        rng = np.random.default_rng(492)
        states = rng.normal(size=(523, 4))*[.003, .003, .002, .002]
        states[128:256, 0] = np.linspace(.92, 1.08, 128)
        states[256:384, 2] = np.linspace(-.12, .12, 128)
        energy = np.linspace(100000., 300000., len(states))
        bundled = tracer.trace(states, energy, keep=len(states))
        self.assertTrue(bundled.hit.any() and (bundled.stop_index >= 0).any())
        pieces = [tracer.trace(states[i:i+23], energy[i:i+23], keep=23)
                  for i in range(0, len(states), 23)]
        for name in ("xy_mm", "final_mm", "stop_index", "stop_z_mm", "hit"):
            scalar = np.concatenate([getattr(row, name) for row in pieces])
            self.assertEqual(getattr(bundled, name).tobytes(), scalar.tobytes(), name)

    def test_powered_and_unpowered_joint_steps_match_scalar_with_checkpoints(self):
        from temsim.fem.projector_transport import _trace

        g = replace(self.haadf, sample_z_mm=0., detector_z_mm=8., inner_mm=0.,
                    stops=((0., 4., 2., "bore"), (4., 8., .42, "plate")))
        tracer = ProjectorTransport(uniform_field(g, .03), g, {"OL": 1.})
        rng = np.random.default_rng(61238)
        # Include normal, skew and longitudinal coefficients. Clocking and
        # source-order changes at the boundaries require the ordinary RHS.
        field = np.zeros((2*len(tracer.z)-1, 11))
        field[:, 0] = 1.
        field[:160, 0] = 3.
        field[160:400, 3:] = rng.normal(size=(240, 8))*.01
        field[400:560, 0] = 3.
        field[400:560, 3:] = rng.normal(size=(160, 8))*.01
        field[700:820, 0] = 0.
        states = rng.normal(size=(535, 4))*[.05, .05, .002, .002]
        states[128:192, 2] = np.linspace(.04, .16, 64)
        states[256] = [0., -0., -0., 0.]
        factors = np.linspace(.4, .6, len(states))
        obs = np.arange(len(tracer.z))

        def run(part, checkpoint=True):
            incident = states[part]
            end = np.zeros_like(incident) if checkpoint else None
            result = _trace(incident, factors[part], True, tracer.z, tracer.coeff, tracer.dr,
                            tracer.radii, tracer.owners, obs, len(incident), end, hexes=field)
            return result + (end,) if checkpoint else result

        grouped = run(slice(None))
        self.assertTrue((grouped[2] >= 0).any() and (grouped[2] == -1).any())
        scalar = [run(slice(i, i+7)) for i in range(0, len(states), 7)]
        preview = [run(slice(i, i+16)) for i in range(0, len(states), 16)]
        for a, pieces in zip(grouped, zip(*preview), strict=True):
            self.assertEqual(a.tobytes(), np.concatenate(pieces).tobytes())
        for a, pieces in zip(grouped, zip(*scalar), strict=True):
            self.assertEqual(a.tobytes(), np.concatenate(pieces).tobytes())
        for a, b in zip(grouped[:-1], run(slice(None), False), strict=True):
            self.assertEqual(a.tobytes(), b.tobytes())

    def test_live_and_bulk_packet_widths_keep_the_same_ordered_observations(self):
        g = replace(self.haadf, sample_z_mm=0., detector_z_mm=5., inner_mm=0.,
                    stops=((0., 5., 3., "bore"),))
        tracer = ProjectorTransport(uniform_field(g, -.03), g, {"OL": 1.})
        rng = np.random.default_rng(682)
        field = np.zeros((2*len(tracer.z)-1, 11))
        field[150:450, 0] = 1.
        field[260:450, 3:] = rng.normal(size=(190, 8))*.001
        tracer.hexes = field
        states = rng.normal(size=(1031, 4))*[.02, .02, .001, .001]
        energies = np.linspace(299998., 300002., len(states))
        reference = [tracer.trace(states[i:i+19], energies[i:i+19], keep=19)
                     for i in range(0, len(states), 19)]
        for size in (64, 1031):
            result = tracer.trace(states[:size], energies[:size], keep=size)
            for name in ("xy_mm", "final_mm", "hit", "stop_index", "stop_z_mm"):
                expected = np.concatenate([getattr(piece, name) for piece in reference])[:size]
                self.assertEqual(getattr(result, name).tobytes(), expected.tobytes(), name)

    def test_relativistic_helix_at_two_energies(self):
        g = replace(self.haadf, sample_z_mm=0., detector_z_mm=12., stops=((0., 12., 10., "bore"),))
        tracer = ProjectorTransport(uniform_field(g, .7), g, {"OL": 1.})
        states = np.array([[.12, -.21, .16, .04]]*2)
        energy = np.array([100000., 300000.])
        result = tracer.trace(states, energy)
        # Electron slope rotates by e B dz / p_z. This also tests the sign of
        # the mechanical-to-canonical conversion at a displaced launch point.
        t = .16 + .04j
        omega = .7*c*.001*np.sqrt(1. + abs(t)**2)/np.sqrt(energy*(energy+2.*REST_EV))
        expected = .12 - .21j + t*np.expm1(1j*omega*12.)/(1j*omega)
        actual = result.final_mm[:, 0] + 1j*result.final_mm[:, 1]
        np.testing.assert_allclose(actual, expected, rtol=0., atol=2.e-9)

    def test_drift_distinguishes_hole_hit_dpa_and_earlier_liner_loss(self):
        g = self.haadf
        tracer = ProjectorTransport(uniform_field(g), g, {"OL": 1.})
        states = np.zeros((4, 4))
        states[:, 2] = [0., .004, .009, .015]
        result = tracer.trace(states, 300000.)
        np.testing.assert_array_equal(result.hit, [False, True, False, False])
        np.testing.assert_array_equal(result.stop_index, [-1, -1, 3, 1])
        np.testing.assert_allclose(result.final_mm[:2], states[:2, 2:]*(g.detector_z_mm-g.sample_z_mm))
        self.assertTrue(np.isnan(result.final_mm[2:]).all())
        self.assertTrue(np.isnan(result.xy_mm[2:, -1]).all())
        self.assertAlmostEqual(result.stop_z_mm[2], 2586.8)
        # Collision with the long cylindrical liner is resolved to one integration step.
        intersection = g.sample_z_mm + 2.88/.015
        self.assertGreaterEqual(result.stop_z_mm[3], intersection - 1.e-8)
        self.assertLessEqual(result.stop_z_mm[3], intersection + np.max(np.diff(tracer.z)))

    def test_selectable_plates_stop_at_entrance_even_between_field_knots(self):
        g = projector_geometry(self.profile, "haadf", objective_um=100., selected_area_um=200.)
        tracer = ProjectorTransport(uniform_field(g), g, {"OL": 1.})
        result = tracer.trace([[0., 0., .04, 0.], [0., 0., 0., .004]], 300000., keep=0)
        self.assertEqual([g.stops[i][3] for i in result.stop_index],
                         ["objective_aperture", "selected_area_aperture"])
        np.testing.assert_allclose(result.stop_z_mm, [1600.6, 1824.3], rtol=0., atol=1.e-9)
        self.assertFalse(result.hit.any())
        self.assertEqual(len(result.xy_mm), 0)

    def test_reject_inconsistent_field_or_nonforward_state(self):
        g = self.haadf
        field = uniform_field(g)
        with self.assertRaisesRegex(ValueError, "on axis"):
            ProjectorTransport(replace(field, bz_t_per_a_r=field.bz_t_per_a_r+.1), g, {"OL": 1.})
        with self.assertRaisesRegex(ValueError, "Bore"):
            ProjectorTransport(replace(field, radii_mm=field.radii_mm*.9), g, {"OL": 1.})
        tracer = ProjectorTransport(field, g, {"OL": 1.})
        with self.assertRaisesRegex(ValueError, "forward momentum"):
            tracer.trace([[0., 0., .8, .8]], 300000., canonical=True)
        with self.assertRaisesRegex(ValueError, "forward momentum"):
            tracer.trace([[0., 0., .8, .8]], 300000., canonical=True, check_turns=True)
        with self.assertRaises(ValueError):
            tracer.trace(np.zeros((1, 4)), 0.)

    def test_checked_axial_turn_is_neither_a_wall_hit_nor_a_camera_arrival(self):
        from temsim.fem.projector_turns import TURNED
        g = replace(self.haadf, sample_z_mm=0., detector_z_mm=.5, stops=((0., .5, 10., "bore"),))
        field = uniform_field(g)
        rigidity = np.sqrt(300000.*(300000.+2*REST_EV))/(c*.001)
        # Uniform radial profile with k(z)=10z. The reference axis is unaffected.
        axis = 20.*rigidity*field.z_mm[:, None]
        field = replace(field, bz_t_per_a=axis, bz_t_per_a_r=np.repeat(axis[:, None], 11, axis=1))
        tracer = ProjectorTransport(field, g, {"OL": 1.})
        states = np.zeros((3, 4))
        states[:, 0] = [1., -1., 0.]
        with self.assertRaisesRegex(ValueError, "forward momentum"):
            tracer.trace(states, 300000.)
        result = tracer.trace(states, 300000., check_turns=True)
        np.testing.assert_array_equal(result.stop_index, [TURNED, TURNED, -1])
        self.assertFalse(result.hit.any())
        self.assertTrue(np.isnan(result.final_mm[:2]).all())
        self.assertTrue(np.isfinite(result.final_mm[2]).all())
        self.assertTrue(.09 < result.stop_z_mm[0] < .12)
        self.assertAlmostEqual(*result.stop_z_mm[:2], places=8)
        left, right = result.turn_checks
        np.testing.assert_allclose(left["xy_mm"], -np.array(right["xy_mm"]), atol=1.e-8)
        self.assertEqual(left["outcome"], "turn")
        self.assertLess(left["momentum_norm_error"], 1.e-6)

    def test_calibrated_haadf_symmetry_and_independent_pencil_check(self):
        g = self.haadf
        field = projector_field(self.profile, g.detector_z_mm, step_mm=.05, pitch_mm=.75)
        fit = calibrate(field, g, "diffraction", target=50.)
        tracer = ProjectorTransport(field, g, fit.currents_a)
        # Both transverse coordinates and momenta must approach the full
        # calibrated laboratory map, including rotation, in the paraxial limit.
        pencil = 1.e-7*np.eye(4)
        launches = np.vstack((pencil, [0., 0., .02, 0.], [0., 0., 0., .05]))
        result = tracer.trace(np.vstack((launches, -launches)), fit.energy_ev, canonical=True)
        n = len(launches)
        np.testing.assert_array_equal(result.stop_index, -1)
        np.testing.assert_allclose(result.xy_mm[:n], -result.xy_mm[n:], rtol=0., atol=1.e-12)
        np.testing.assert_array_equal(result.hit, ([False]*5 + [True])*2)
        expected = fit.xy(pencil[:, :2], pencil[:, 2:]*1000., canonical=True)
        np.testing.assert_allclose(result.final_mm[:4]/1.e-7, expected/1.e-7, rtol=0., atol=5.e-5)
        check = verify_projector(tracer, fit)
        self.assertEqual(check["status"], "PASS")
        self.assertLess(check["a_norm"], .001)
        self.assertAlmostEqual(check["b_norm_mm"], 50., delta=.05)
        # A stale PASS must not mask a change in the physical winding or the requested scale.
        unpowered = ProjectorTransport(field, g, fit.currents_a | {"P2": 0.})
        with self.assertRaisesRegex(ValueError, "verification failed"):
            verify_projector(unpowered, fit)
        with self.assertRaisesRegex(ValueError, "verification failed"):
            verify_projector(tracer, replace(fit, target=60.))
