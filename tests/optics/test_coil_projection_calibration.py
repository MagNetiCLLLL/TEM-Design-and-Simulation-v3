"""Independent transfer, finite-pair and bounded-gain checks for Ideal Coil."""
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import c, e, m_e, mu_0

from tools.nanoprobe_total_field import calibrate_coil_projection as optics
from tools.nanoprobe_total_field import coil_projection_limit as bounds


class RoundTransferTests(unittest.TestCase):
    def test_electric_shift_uses_signed_unit_rays_on_both_sides(self):
        length = 60.
        z = np.linspace(0., length, 2401)
        radial = 2.e-8
        # Differentiate sin(sqrt(k²-q) L) / sqrt(k²-q) at q=0.
        # The first and second conjugates have opposite sensitivities.
        for n in (1, 2):
            k = n*np.pi/length
            shift = optics._radial_shift(z, np.full_like(z, k), np.full_like(z, radial))
            self.assertAlmostEqual(shift, (-1)**(n+1)*radial*length/(2.*k*k), places=12)

    def test_radial_audit_matches_captured_first_cell_and_preserves_magnetic_transfer(self):
        from temsim.physics.electric_potential_snapshot import ElectricPotentialSnapshot
        from temsim.physics.planar_gun_field import PlanarGunField

        length = 60.
        start, stop = optics.SAMPLE_MM, optics.SAMPLE_MM+length
        state = SimpleNamespace(beam_voltage_kv=300., sample=SimpleNamespace(z_mm=start),
                                camera=SimpleNamespace(z_mm=stop))
        # Linear gradient in z. The third radial row must not enter the result.
        radius, delta = .001, .0001220703125
        grid = PlanarGunField({}, [0., radius, 2*radius], [.001*start, .001*stop],
                              [[300000., 300000.], [300000., 300000.+delta], [0., 0.]])
        field = ElectricPotentialSnapshot.from_provider(grid)
        row = SimpleNamespace(kind="electric", source_id="fixture", potential=field)
        runtime = SimpleNamespace(snapshot=SimpleNamespace(contributions=[row]))
        currents = np.ones(len(optics.DRIVES)+1+len(optics.PROJECTORS))
        basis = np.zeros((len(currents), 2*round(length/optics.STEP_MM)+1))
        magnetic = optics.audit(currents @ basis)
        with patch("temsim.input_io.input_scope"), \
                patch("temsim.physics.unified_field_runtime.get_unified_field_runtime", return_value=runtime):
            paraxial = optics._report(state, "imaging", basis, currents, False)["paraxial"]
            runtime.snapshot.contributions.clear()
            with self.assertRaisesRegex(ValueError, "one captured"):
                optics.electric_audit(state, currents @ basis, magnetic)
        for key, value in magnetic.items():
            self.assertEqual(paraxial[key], value)
        # Integrate the drift Green function z*(L-z) against the ramp.
        energy = 300000.
        rest = m_e*c*c/e
        mean = (energy+rest)/(energy*(energy+2.*rest))*delta/(radius*1000.)**2
        shift = mean*length**3/6.
        self.assertAlmostEqual(paraxial["electric_shift_b_mm"], shift, places=13)
        self.assertAlmostEqual(paraxial["image_residual_combined_b_mm"],
                               magnetic["image_residual_b_mm"]+shift, places=13)
        self.assertEqual(paraxial["electric_radial_audit"]["potential_sha256"], field.digest)

    def test_fifth_zero_shooting_preserves_negative_image_parity(self):
        from tools.nanoprobe_total_field.search_coil_branches import shoot

        # In a uniform solenoid the fifth zero has unit gain and four
        # interior conjugates. Opposite currents change only the rotation.
        fields = np.zeros((5, 140))
        fields[1] = .001
        for sign in (1., -1.):
            gain, currents, peak = shoot(fields, 100./140., np.array([sign, 0., 0., 0.]))
            self.assertAlmostEqual(gain, 1., places=9)
            self.assertAlmostEqual(peak, 20./np.pi, places=9)
            np.testing.assert_allclose(currents, [sign*50.*np.pi, 0., 0., 0.])
        self.assertIsNone(shoot(fields, 100./140., np.array([0., 1., 0., 0.])))

    def test_drift_and_immersed_solenoid(self):
        length = 80.
        data = optics.audit(np.zeros(3201), step=.05, start=0.)
        np.testing.assert_allclose(data["transfer"], [[1., length], [0., 1.]], atol=1.e-11)
        rate = np.pi/2./length
        for sign in (-1, 1):
            data = optics.audit(np.full(3201, rate*sign), step=.05, start=0.)
            np.testing.assert_allclose(data["transfer"], [[0., 1./rate], [-rate, 0.]], atol=1.e-11)
            # Zero mechanical slope in a uniform solenoid stays at the initial radius.
            self.assertAlmostEqual(data["lab_position_gain_norm"], 1., places=10)
            self.assertAlmostEqual(data["camera_length_mm"], 1./rate, places=10)

    def test_camera_conjugate_not_counted_as_intermediate(self):
        rates = np.full(20001, np.pi/10.)
        result = optics.audit(rates, .005, 100.)
        np.testing.assert_allclose(result["intermediate_images_mm"], [110., 120., 130., 140.])
        self.assertAlmostEqual(result["image_residual_b_mm"], 0., places=9)
        self.assertAlmostEqual(result["determinant"], 1., places=10)

    def test_rotating_angular_crossings_keep_camera_bracket_and_remove_cubic_term(self):
        z = np.arange(0., 11., .1)
        tilts = [.001, .01]
        distances = [2., 5.25, 10.88]
        radial = z.copy()
        for root_mm in distances:
            radial *= (1.-z/root_mm)
        # Camera is the last recorded plane at 10.9 mm. Unlike the two other
        # reversals, a near-terminal focus can lie within its final step.
        vectors = []
        for angle in np.tan(np.asarray(tilts)*.001):
            radius = angle*.001*(radial + 1.e10*angle**2*z)
            point = radius*np.exp(1j*z*.9)
            vectors.extend((point, -point, 1j*point, -1j*point))
        paths = np.column_stack(vectors)+3.e-6j
        result = optics.angular_crossings(z, paths.real, paths.imag, tilts)
        np.testing.assert_allclose([cross["z_mm"] for cross in result["reversals"]],
                                   distances, atol=.002)
        self.assertAlmostEqual(result["angular_gain_at_camera_mm"], abs(radial[-1]), places=9)
        self.assertLess(result["reversals"][-1]["distance_to_camera_mm"], .05)
        paths[-1, -1] = np.nan
        with self.assertRaises(ValueError):
            optics.angular_crossings(z, paths.real, paths.imag, tilts)

    def test_opposite_laboratory_pairs_separate_offset_rotation_and_gain(self):
        # Every pair uses the actual count in native_pairs, including the clipping example.
        def linear_transport(state, plan, phase, incident):
            self.assertFalse(incident)
            self.assertTrue(np.all(phase[:, 5] == 300000.))
            xy = (3.*phase[:, ::2][:, :2] + .05*phase[:, 1:4:2]) @ np.array([[0., 1.], [-1., 0.]])
            xy += np.array([1.e-4, 2.e-4])
            n = len(phase)
            labels = np.full(n, "camera")
            labels[-1] = "wall"
            return (None, np.zeros(n, bool), np.full(n, 2.), labels, np.array([1., 2.]),
                    np.array([xy[:, 0], xy[:, 0]]), np.array([xy[:, 1], xy[:, 1]]))

        state = SimpleNamespace(camera=SimpleNamespace(inserted=True, key="camera", z_mm=2.),
                                sample=SimpleNamespace(z_mm=1.), beam_voltage_kv=300.)
        with patch("temsim.input_io.input_scope"), patch("temsim.calculation_manifest.solver_source_snapshot"), \
                patch("temsim.physics.instrument_magnetic.active_column_events", return_value=()), \
                patch("temsim.editor_batch_job._plan"), \
                patch("temsim.editor_batch_job._transport", side_effect=linear_transport):
            rows = optics.native_pairs(state)["projection_trials"]
        self.assertAlmostEqual(rows[0]["position_gain"], 3.)
        self.assertAlmostEqual(rows[0]["rotation_deg"], 90.)
        self.assertAlmostEqual(rows[-2]["angular_gain_mm"], 50.)
        self.assertEqual(rows[-1]["camera_hits"], 3)
        self.assertNotIn("angular_gain_mm", rows[-1])
        self.assertEqual(rows[-1]["terminal_z_mm"], [2.]*4)


class ProjectionLimits(unittest.TestCase):
    def test_signed_field_enclosures_cover_continuous_loop_extrema(self):
        reg = SimpleNamespace(origin_array_m=np.zeros(3), rotation_array=np.eye(3))
        pack = SimpleNamespace(registration=reg, _loops=[(.02, .012, 40.)])
        current = {"winding_current_definition": {"current_a": 2.}}
        owner = SimpleNamespace(coils=[pack], provenance=current)
        edges = np.array([-15., 8., 14., 20.])
        lower, upper = bounds.rate_enclosure({"lens": owner}, edges, 300., ["lens"])
        for i in range(len(edges)-1):
            z = np.linspace(edges[i], edges[i+1], 101)*.001
            value = bounds.larmor_factor(300.)*mu_0*10.*.02**2/(.02**2+(z-.012)**2)**1.5
            self.assertTrue(np.all(lower[i, 1] <= value))
            self.assertTrue(np.all(upper[i, 1] >= value))

    def test_reversed_groups_excluded_only_on_adjustable_lenses(self):
        reg = SimpleNamespace(origin_array_m=np.zeros(3), rotation_array=np.eye(3))
        forward = SimpleNamespace(registration=reg, _loops=[(.02, .012, -40.)])
        reverse = SimpleNamespace(registration=reg, _loops=[(.02, .012, 5.)])
        current = {"winding_current_definition": {"current_a": -2.}}
        owners = {"DL": SimpleNamespace(coils=[forward, reverse], provenance=current),
                  "P1": SimpleNamespace(coils=[forward], provenance=current)}
        edges = [-15., 8., 14., 20.]
        with self.assertRaisesRegex(ValueError, "DL: .*reversed groups"):
            bounds.rate_enclosure(owners, edges, 300., ["DL"])
        # A negative master current alone is valid. The counter-wound DL
        # contributes its actual signed field in the fixed column.
        lo, hi = bounds.rate_enclosure(owners, edges, 300., ["P1"])
        self.assertTrue(np.all(lo[:, 1] > 0.))
        self.assertTrue(np.all(lo[:, 0] < 0.))
        self.assertTrue(np.all(hi >= lo))

    def test_comparison_excludes_last_slab_and_bounds_transfer(self):
        widths = np.full(100, .1)
        self.assertEqual(bounds._crossings(np.full(100, np.pi/2.), widths), 4)
        self.assertGreaterEqual(bounds._crossings(np.full(100, np.pi*.55), widths), 5)
        scales = np.geomspace(.001, 2., 40)
        rng = np.random.default_rng(5)
        for _ in range(20):
            rates = rng.uniform(.1, 1., len(widths))
            lo, hi = .9*rates, 1.2*rates
            matrix = np.eye(2)
            for k, dz in zip(rates, widths):
                c, s = np.cos(k*dz), np.sin(k*dz)
                matrix = np.array([[c, s/k], [-k*s, c]]) @ matrix
            gain = bounds._log_gain(lo, hi, widths, scales, np.diff(np.log(scales)), np.inf)
            self.assertLessEqual(abs(matrix[0, 0]), np.exp(gain))
