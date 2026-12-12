import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.physics.corrector_conjugacy import (
    component_plane_mm, coma_free_planes, images_of_plane, load_definitions, radial_coma,
    source_relay_diagnostic)
from tools.nanoprobe_total_field import conjugacy


class ThinColumn:
    """Analytic tracer: drifts and thin round lenses (power, Larmor rotation, spherical term)."""

    def __init__(self, lenses, specimen_mm, step_mm=0.05):
        self.lenses = sorted(lenses)           # (z_mm, focal_mm, rotation_rad, spherical_per_mm2)
        self.specimen_mm = specimen_mm
        self.step_mm = step_mm

    def __call__(self, z_start_mm, initial):
        z = np.unique(np.r_[z_start_mm, np.arange(z_start_mm, self.specimen_mm, self.step_mm), self.specimen_mm])
        state = np.array(initial, float)
        u = (state[:, 0] + 1j * state[:, 1]) * 1e3   # mm
        w = state[:, 2] + 1j * state[:, 3]
        xy = np.empty((len(state), len(z), 2))
        here = z_start_mm
        events = [lens for lens in self.lenses if z_start_mm <= lens[0] < self.specimen_mm]
        for k, plane in enumerate(z):
            while events and events[0][0] <= plane:
                at, focal, rotation, spherical = events.pop(0)
                u = u + w * (at - here)
                here = at
                w = w - u / focal - spherical * u * abs(u) ** 2
                u, w = u * np.exp(1j * rotation), w * np.exp(1j * rotation)
            u = u + w * (plane - here)
            here = plane
            xy[:, k] = np.column_stack((u.real, u.imag)) * 1e-3
        end = np.column_stack((u.real * 1e-3, u.imag * 1e-3, w.real, w.imag))
        return z, xy, end


class ConjugacyAlgorithmTests(unittest.TestCase):
    def test_source_relay_excludes_images_outside_the_transfer_pair(self):
        planes = {"probe_tl22_lens": 90., "probe_tl21_lens": 110.,
                  "probe_tl12_lens": 160., "probe_dp12_scan_deflector": 200., "mini_condenser": 260.}
        with patch("temsim.physics.corrector_conjugacy.component_plane_mm", side_effect=planes.__getitem__):
            for f, expected in [(30., 20.), (45., None)]:
                column = ThinColumn([(100. + 2*f, f, 0., 0.)], 400.)
                row = source_relay_diagnostic(column, 400.)
                self.assertNotIn("status", row)
                if expected is None:
                    self.assertIsNone(row["image"])
                    self.assertIsNone(row["plane_offset_mm"])
                else:
                    self.assertAlmostEqual(row["plane_offset_mm"], expected, places=4)

    def test_inverting_relay_has_unit_magnification(self):
        f = 30.0
        column = ThinColumn([(100.0 + 2 * f, f, 0.0, 0.0)], specimen_mm=400.0)
        images = images_of_plane(column, 100.0, 400.0)
        self.assertEqual(len(images), 1)
        self.assertAlmostEqual(images[0]["z_mm"], 100.0 + 4 * f, delta=1e-3)
        self.assertAlmostEqual(images[0]["magnification_magnitude"], 1.0, places=4)
        self.assertAlmostEqual(abs(images[0]["rotation_rad"]), math.pi, places=4)

    def test_rotation_is_reported(self):
        column = ThinColumn([(160.0, 30.0, 0.3, 0.0)], specimen_mm=400.0)
        image, = images_of_plane(column, 100.0, 400.0)
        self.assertAlmostEqual(image["rotation_rad"], 0.3 - math.pi, places=4)
        self.assertAlmostEqual(image["line_focus_split_mm"], 0.0, places=8)
        self.assertIsNone(image["major_object_axis_rad"])

    def test_central_difference_resolves_two_foci_in_one_step_with_even_deflection(self):
        def relay(z_start, rays):
            z = np.array([z_start, 1., 5., 6., 11., 12.])
            # Distinct image planes for two axes, with an additional even-order term.
            linear = (z[:, None] - [5.2, 5.6]) * 1e-3
            slopes = rays[:, None, 2:]
            xy = rays[:, None, :2] * [1., 2.] + slopes * linear + 100 * slopes**2
            return z, xy, np.column_stack((xy[:, -1], rays[:, 2:]))

        image, = images_of_plane(relay, 0., 12.)
        self.assertAlmostEqual(image["z_mm"], 5.4)
        np.testing.assert_allclose(image["line_foci_mm"], [5.2, 5.6])
        self.assertAlmostEqual(image["line_focus_split_mm"], .4)
        self.assertGreater(image["one_sided_difference_m_per_rad"], 0.)
        self.assertAlmostEqual(image["major_object_axis_rad"], math.pi / 2)
        self.assertAlmostEqual(image["major_image_axis_rad"], math.pi / 2)

    def test_nonzero_minimum_does_not_imply_two_real_foci(self):
        def relay(z_start, rays):
            z = np.arange(11.)
            slopes = rays[:, None, 2:]
            xy = slopes * (z[:, None] - 5.) * 1e-3 + slopes[:, :, ::-1] * [-1e-5, 1e-5]
            return z, xy, np.column_stack((xy[:, -1], rays[:, 2:]))

        image, = images_of_plane(relay, 0., 10.)
        self.assertEqual(image["line_foci_mm"], [])
        self.assertIsNone(image["line_focus_split_mm"])

    def test_stale_fem_profile_is_rejected_before_loading_tables(self):
        profile = {"format": "nanoprobe-total-field-v1", "assets": {}}
        with self.assertRaisesRegex(ValueError, "Rebuild FEM fields"):
            conjugacy.tracer_for(profile)

    def test_active_grid_includes_the_same_magnetic_knots_as_transport(self):
        profile = dict(format="nanoprobe-total-field-v1", specimen_upper_surface_z_mm=1600,
                       solution_sha256="mag", electrode_request_sha256="elec",
                       electrostatic={"gun_exit_kinetic_energy": {"current_weighted_mean_eV": 300000}},
                       assets={"column_table": {"sha256": "b"}, "electric_fem": {"sha256": "e"}})
        reference, knots = np.array([.45, 1.6]), np.array([.65, .66, .67])
        with (TemporaryDirectory() as tmp,
              patch.object(conjugacy, "input_file", side_effect=lambda p, k: Path(tmp) / (k + ".npz")),
              patch.object(conjugacy, "validate_active_fem_profile", return_value={"column_table_sha256": "b"}),
              patch.object(conjugacy, "validate_gun_handoff", return_value=450.),
              patch.object(conjugacy, "load_profile", return_value={"file_sha256": "e", "request_sha256": "elec"}),
              patch.object(conjugacy, "FEMPrincipalTracer") as tracer):
            np.savez(Path(tmp) / "original_source.npz", z=reference)
            np.savez(Path(tmp) / "column_table.npz", z_m=knots, field_sha="mag")
            np.savez(Path(tmp) / "electric_fem.npz", r=[], z=[], voltage=[], sha="elec")
            conjugacy.tracer_for(profile)
            expected = conjugacy.column_grid(reference, .45, magnetic_z_m=knots)
            np.testing.assert_array_equal(tracer.call_args.args[2], expected)
            np.savez(Path(tmp) / "column_table.npz", z_m=knots, field_sha="other")
            with self.assertRaisesRegex(ValueError, "magnetic and electric fields"):
                conjugacy.tracer_for(profile)

    def test_coma_at_a_point_or_line_image_of_the_pivot(self):
        # An inverting relay magnifies positions by -2 and angles by -1/2.
        # B is singular for both a point image and a single focused axis.
        for y_drift in (0., .007):
            def relay(pivot, rays):
                tx, ty = rays[:, 2:].T
                landing = -2 * rays[:, :2]
                landing[:, 1] += y_drift * ty
                # This cubic vanishes on each principal ray. Its odd part
                # under x tilt is (0.12 - 0.065i) * tilt * 4 Im(w)^2.
                landing += (tx * ty**2)[:, None] * [.12, -.065]
                z = np.array([pivot, pivot + 100.])
                xy = np.stack((rays[:, :2], landing), axis=1)
                return z, xy, np.column_stack((landing, -.5 * rays[:, 2:]))

            with self.subTest(y_drift=y_drift):
                result = radial_coma(relay, 100., .02, 1e-3)
                self.assertAlmostEqual(result["radial_m_per_rad3"], .24)
                self.assertAlmostEqual(result["anisotropic_m_per_rad3"], -.13)

    def test_stop_shift_coma_of_a_thin_lens(self):
        # One thin lens with spherical aberration: coma grows linearly with the
        # pivot distance in front of the lens and vanishes at the lens plane.
        lens_mm = 380.0
        column = ThinColumn([(lens_mm, 20.0, 0.0, 2e-3)], specimen_mm=400.0)
        near = radial_coma(column, lens_mm - 10.0, 0.02, 1e-3)["radial_m_per_rad3"]
        far = radial_coma(column, lens_mm - 20.0, 0.02, 1e-3)["radial_m_per_rad3"]
        at = radial_coma(column, lens_mm, 0.02, 1e-3)["radial_m_per_rad3"]
        self.assertLess(near, 0.0)
        self.assertAlmostEqual(far / near, 2.0, places=3)
        self.assertLess(abs(at), 1e-9 * abs(near))

    def test_coma_free_plane_between_opposite_spherical_terms(self):
        # Positive and negative spherical terms give a pivot where their coma cancels.
        column = ThinColumn([(370.0, 25.0, 0.0, 2e-3), (385.0, 15.0, 0.0, -4e-3)], specimen_mm=400.0)
        zeros, scan = coma_free_planes(column, 150.0, 369.0, 0.02, 1e-3, step_mm=10.0)
        self.assertEqual(len(zeros), 1, zeros)
        scale = max(abs(row["radial_m_per_rad3"]) for row in scan)
        self.assertLess(abs(radial_coma(column, zeros[0], 0.02, 1e-3)["radial_m_per_rad3"]), 1e-6 * scale)

    def test_extra_angles_are_diagnostic_only(self):
        report = {"status": "PASS", "relations": {"hp1_to_coma_free": {
            "search_interval_mm": [340., 399.], "images": [{"z_mm": 381.}]
        }}}
        with patch("temsim.physics.corrector_conjugacy.coma_free_planes",
                   side_effect=[([380., 359.], []), ([], [])]) as scan:
            rows = conjugacy.angle_diagnostic(None, report, [28.54, 30.])
            self.assertAlmostEqual(scan.call_args_list[0].args[3], .02854)
            self.assertEqual(rows[0]["plane_offset_mm"], 1.)
            self.assertIsNone(rows[1]["plane_offset_mm"])
            self.assertEqual(report["status"], "PASS")
            with self.assertRaisesRegex(ValueError, "positive finite"):
                conjugacy.angle_diagnostic(None, report, [np.nan])

    def test_definitions_resolve_installed_planes(self):
        definitions = load_definitions()
        hp2 = component_plane_mm(definitions["hp2_to_hp1"]["source_component"])
        hp1 = component_plane_mm(definitions["hp2_to_hp1"]["target_component"])
        self.assertAlmostEqual(hp2, 1144.5, places=6)
        self.assertAlmostEqual(hp1, 1300.85, places=6)


if __name__ == "__main__":
    unittest.main()
