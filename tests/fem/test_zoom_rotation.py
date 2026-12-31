"""Rotation-constrained branch refinement with a synthetic signed field basis."""
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.constants import c

from temsim.fem.projector_calibration import calibrate, validate_setting
from temsim.fem.projector_geometry import ProjectorGeometry
from temsim.physics.fei_tip_transport import REST_EV


def fixture(phase):
    # At equal currents the field is uniform and the transfer is analytical.
    # Departures from the four nominal drives have independent angular and
    # focusing effects, even where the winding fields overlap.
    z = np.linspace(0., 10., 401)
    k = .0005*c/np.sqrt(300000.*(300000.+2.*REST_EV))
    pulses = np.exp(-((z[:, None] - [2., 3.5, 6., 8.])/.8)**2)
    basis = np.column_stack((phase/10.-pulses.sum(axis=1), pulses))/k
    field = SimpleNamespace(names=("OL", "DL", "IL", "P1", "P2"), z_mm=z,
                            bz_t_per_a=basis, currents_a=np.ones(5))
    geometry = ProjectorGeometry(0., "camera", 10., 0., 10., 2048,
                                 ((0., 10., 5., "bore"), (3.127, 5.832, 4., "foil")), ())
    return field, geometry


class ZoomRotationTests(unittest.TestCase):
    def test_rotation_on_either_parity_and_across_full_turns(self):
        drives = dict(DL=1.001, IL=.998, P1=.9995, P2=1.003)
        for phase, signed_a, orientation in ((np.pi, -1., -359.93), (2*np.pi, 1., 359.93)):
            field, geom = fixture(phase)
            result = calibrate(field, geom, "imaging", target=1., drives=drives,
                               rotation_deg=orientation)
            self.assertEqual(result.currents_a["OL"], 1.)
            self.assertAlmostEqual(result.a[-1], signed_a, places=9)
            self.assertAlmostEqual(result.b_mm[-1], 0., places=9)
            x, y = result.xy([1., 0.], [0., 0.], canonical=True)
            self.assertAlmostEqual(x, np.cos(np.radians(orientation)), places=9)
            self.assertAlmostEqual(y, np.sin(np.radians(orientation)), places=9)
            self.assertLess(abs(result.validation["angle_error_deg"]), 1.e-7)
            self.assertEqual(result.validation["target_rotation_deg"], orientation)
            self.assertEqual(drives["DL"], 1.001)

    def test_live_preparation_keeps_both_transfer_checks_and_the_full_transport(self):
        from temsim.fem.projector import _held_live_transport
        from temsim.fem.projector_transport import ProjectorTransport

        field, geom = fixture(np.pi)
        field.radii_mm = np.arange(25)*.25
        field.bz_t_per_a_r = np.repeat(field.bz_t_per_a[:, None], len(field.radii_mm), axis=1)
        field.meta = {}
        args = field, geom, "imaging", 1., 300000., np.ones(5)
        direct = validate_setting(*args, sa_plane=True)
        expected = ProjectorTransport(field, geom, direct.currents_a, subdivide=2)
        options = dict(sa_plane=True, subdivision=2, verification_fields=None)
        actual, tracer = _held_live_transport(*args, **options)
        self.assertEqual(actual.report(), direct.report())
        self.assertEqual(tracer.coeff.tobytes(), expected.coeff.tobytes())
        with self.assertRaisesRegex(ValueError, "orientation"):
            _held_live_transport(*args, rotation_deg=180., **options)

    def test_verification_rejects_a_wrong_rotation_at_correct_scale_and_focus(self):
        field, geom = fixture(np.pi)
        args = field, geom, "imaging", 1., 300000., np.ones(5)
        free = validate_setting(*args)
        self.assertNotIn("angle_error_deg", free.validation)
        with self.assertRaisesRegex(ValueError, "orientation"):
            validate_setting(*args, rotation_deg=180.)

    def test_diffraction_parity_is_the_sign_of_b_even_when_a_is_zero(self):
        drives = dict.fromkeys(("DL", "IL", "P1", "P2"), 1.)
        for phase in (np.pi/2, 3*np.pi/2):
            field, geom = fixture(phase)
            result = calibrate(field, geom, "diffraction", target=10./phase,
                               drives=drives, rotation_deg=90.)
            self.assertAlmostEqual(result.a[-1], 0., places=8)
            self.assertEqual(np.sign(result.b_mm[-1]), np.sign(np.sin(phase)))
            self.assertAlmostEqual(result.validation["angle_error_deg"], 0., places=7)
            with self.assertRaisesRegex(ValueError, "orientation"):
                validate_setting(field, geom, "diffraction", 10./phase, 300000.,
                                 np.ones(5), rotation_deg=-90.)

    def test_only_finite_branch_targets_may_lock(self):
        field, geom = fixture(np.pi)
        nominal = dict.fromkeys(field.names[1:], 1.)
        for mode, angle, drives in (("imaging", np.nan, nominal), ("diffraction", np.inf, nominal),
                                    ("imaging", 0., None)):
            with self.assertRaisesRegex(ValueError, "Rotation lock"):
                calibrate(field, geom, mode, target=1., drives=drives, rotation_deg=angle)
