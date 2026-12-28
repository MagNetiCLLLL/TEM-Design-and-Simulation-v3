"""Objective-gap boundary conditions, regular vacuum field and profile metrics."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import trapezoid

from temsim.fem import objective_field as gap
from tools.nanoprobe_total_field import objective_profile


WEIGHTS = np.array([2., 1., -4., .5, .5])


class ObjectiveFieldTests(unittest.TestCase):
    def test_zero_integral_and_support(self):
        z = gap.CENTER_MM+np.linspace(-3.6, 3.6, 1441)
        field = gap.boundary(z, WEIGHTS)
        np.testing.assert_allclose(gap.boundary(gap.CENTER_MM+gap.CENTERS_MM, WEIGHTS),
                                   WEIGHTS, atol=1.e-12)
        self.assertLess(abs(trapezoid(field, z)), 1.e-12)
        self.assertTrue(np.all(field[abs(z-gap.CENTER_MM) > gap.HALF_GAP_MM+1.e-10] == 0.))
        with self.assertRaisesRegex(ValueError, "zero sum"):
            gap.continuation(z, [0.], WEIGHTS+1.)
        for invalid in (WEIGHTS[:-1], [0., 0., 0., 0., float("nan")]):
            with self.assertRaises(ValueError):
                gap.specification(invalid)

    def test_vacuum_divergence_and_curl(self):
        # Axisymmetry leaves div B = dBr/dr + Br/r + dBz/dz and
        # (curl B)_phi = dBr/dz - dBz/dr. Use independent spatial differences.
        z = gap.CENTER_MM+np.array([-2.4, -1.1, -.3, .7, 1.2, 2.1])
        r = np.array([.01, .15, .5, 1.5, 2.35])
        h = 5.e-4

        def derivative(axial):
            def field(step):
                return np.asarray(gap.continuation(z+step if axial else z, r if axial else r+step,
                                                   WEIGHTS))
            return (field(-2*h)-8*field(-h)+8*field(h)-field(2*h))/(12*h)

        br, _ = gap.continuation(z, r, WEIGHTS)
        dbr_z, dbz_z = derivative(True)
        dbr_r, dbz_r = derivative(False)
        self.assertGreater(abs(br).max(), .1)
        np.testing.assert_allclose(dbr_r+br/r+dbz_z, 0., atol=3.e-9)
        np.testing.assert_allclose(dbr_z-dbz_r, 0., atol=3.e-9)
        axis, _ = gap.continuation(z, [0.], WEIGHTS)
        np.testing.assert_array_equal(axis, 0.)

    def test_wall_accuracy_and_bore_convergence(self):
        check = objective_profile._convergence(WEIGHTS)
        self.assertLess(abs(check["quadrature_wall_integral_T_mm"]), 1.e-12)
        self.assertLess(check["original"]["max_gap_wall_error_T"], .01)
        fine = check["double_modes"]
        self.assertLess(fine["max_gap_wall_error_T"], .45*check["original"]["max_gap_wall_error_T"])
        for row in (fine, check["double_period"]):
            self.assertLess(row["max_change_bz_T"], 1.e-11)
            self.assertLess(row["max_change_br_T"], 1.e-11)

    def test_azimuthal_projection_preserves_signed_background(self):
        window = dict(gap_from_tip_mm=[gap.CENTER_MM-gap.HALF_GAP_MM, gap.CENTER_MM+gap.HALF_GAP_MM],
                      bore_radius_mm=gap.WALL_MM)
        study = SimpleNamespace(windows={f"objective_lens/pack-{n}": window for n in (4, 5)})
        z = np.array([gap.START_MM-1., gap.START_MM+1., gap.CENTER_MM-1., gap.CENTER_MM+.8])
        r = np.array([0., .1, gap.WALL_MM])
        source = np.full((len(z), len(r), 8, 3), -.25)
        table = dict(z_m=.001*z, radii_m=.001*r, polar_field_T=source, field_sha="winding-only")
        spec = gap.specification(WEIGHTS)
        mixed = gap.apply_target(study, table, spec)
        np.testing.assert_array_equal(source, -.25)
        delta = mixed["polar_field_T"]-source
        np.testing.assert_array_equal(delta[0], 0.)
        br, bz = gap.continuation(z[1:], r, WEIGHTS)
        np.testing.assert_allclose(delta[1:, :, 0, 0], br, atol=1.e-12)
        np.testing.assert_allclose(delta[1:, :, 2, 1], br, atol=1.e-12)
        np.testing.assert_allclose(delta[1:, :, 3, 2], bz, atol=1.e-12)
        self.assertNotEqual(str(mixed["field_sha"]), "winding-only")
        with self.assertRaisesRegex(ValueError, "repeated"):
            gap.apply_target(study, mixed, spec)
        with self.assertRaisesRegex(ValueError, "Invalid"):
            gap.apply_target(study, table, dict(spec, gap_mm=5.))
        with self.assertRaisesRegex(ValueError, "geometry"):
            gap.apply_target(SimpleNamespace(windows={}), table, spec)

    def test_half_height_needs_only_incoming_side(self):
        # A small opposite-sign precursor precedes the main, negative peak.
        z = np.linspace(-8., 1., 901)
        bz = -4.*np.exp(-np.log(2.)*((z-.4)/2.)**2)+.02*np.exp(-((z+7.)/.4)**2)
        result = objective_profile._axis(z, bz, 0.)
        self.assertAlmostEqual(result["peak_T"], -4., places=8)
        self.assertAlmostEqual(result["peak_z_mm"], .4, places=8)
        self.assertAlmostEqual(result["peak_to_half_peak_mm"], 2., places=8)
        self.assertAlmostEqual(result["specimen_to_half_peak_mm"], 1.6, places=8)
        self.assertFalse(result["peak_at_endpoint"])

    def test_profile_compares_windings_at_fixed_target_current(self):
        z = np.arange(gap.START_MM-1., gap.CENTER_MM+1.81, .25)
        r = np.array([0., .144, gap.WALL_MM])
        field = np.zeros((len(z), len(r), 8, 3))
        field[..., 2] = -2.*np.exp(-((z[:, None, None]-gap.CENTER_MM)/3.)**2)
        base = dict(z_m=z*.001, radii_m=r*.001, polar_field_T=field, field_sha="previous")
        control = dict(base, polar_field_T=1.5*field, field_sha="control")
        window = dict(gap_from_tip_mm=[gap.CENTER_MM-gap.HALF_GAP_MM, gap.CENTER_MM+gap.HALF_GAP_MM],
                      window_from_tip_mm=[1588., 1610.], bore_radius_mm=gap.WALL_MM)
        study = SimpleNamespace(windows={f"objective_lens/pack-{n}": window for n in (4, 5)})
        spec = gap.specification(WEIGHTS*4.)
        mixed = gap.apply_target(study, control, spec)
        before = dict(mode="nano_probe_large_angle", geometry="installed", round_only=False, split=None,
                      field_sha256="previous", c1_diameter_um=200., foil_diameter_um=2.85,
                      lenses_A=dict(C1=1., C2=2., OL=-10.))
        after = dict(before, objective_field=spec, field_sha256=str(mixed["field_sha"]),
                     current_A={"series": -15.}, lenses_A=dict(C1=1., C2=2., OL=-15.),
                     cc_correction=dict(baseline_field_sha256="previous"))
        with (patch.object(objective_profile, "load_bore_table", return_value=base),
              patch.object(objective_profile, "WindowStudy", return_value=study),
              patch.object(objective_profile, "compose_field", return_value=control) as compose,
              patch.object(objective_profile, "trial_fields", side_effect=[(base, 2.85), (mixed, 2.85)])):
            report, columns, _, _ = objective_profile.measure(
                dict(specimen_upper_surface_z_mm=gap.CENTER_MM), before, after)
        compose.assert_called_once_with(study, after["current_A"])
        self.assertAlmostEqual(report["without_target"]["axis"]["specimen_T"], -3.)
        self.assertTrue(report["after"]["gap_wall_opposite_axis_z_mm"])
        self.assertFalse(report["before"]["gap_wall_opposite_axis_z_mm"])
        self.assertLess(report["addition_axial_interpolation"]["max_error_bz_T"], .001)
        np.testing.assert_allclose(columns["after_axis_T"],
                                   columns["without_target_axis_T"]+columns["added_axis_T"])


if __name__ == "__main__":
    unittest.main()
