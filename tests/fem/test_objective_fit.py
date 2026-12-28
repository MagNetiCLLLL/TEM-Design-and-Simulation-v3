"""Local response, fixed apertures and objective search diagnostics."""
import unittest

import numpy as np

from temsim.fem.large_angle_wave import _stationary_positions
from temsim.fem.objective_field import WALL_MM, add_at_nodes, continuation, specification
from temsim.fem.profiles import load_profile
from tools.nanoprobe_total_field import flux_wave, objective_control, objective_fit as fit


class ObjectiveFitTests(unittest.TestCase):
    def test_direct_and_section_pencils_agree_with_traced_field(self):
        root = fit.ROOT / "large_angle_objective"
        ctl = load_profile(root / "objective_control.json")
        sections = load_profile(root / "cc_sections.json")
        convergence = load_profile(root / "cc_convergence.json")
        for key, folder in (("before", "previous"), ("after", "validation")):
            trace = load_profile(root / folder / "result.json")
            self.assertEqual(trace["field_sha256"], sections[key]["field_sha256"])
            self.assertEqual(trace["field_sha256"], convergence[key]["field_sha256"])
            cc = trace["fixed_exit_cc"]["cc_mm"]
            self.assertAlmostEqual(sum(sections[key]["partial_cc_mm"]), cc, places=7)
            self.assertLess(abs(convergence[key]["refined"]["cc_mm"]-cc), 2.e-6)
        self.assertEqual(ctl["field_sha256"], sections["after"]["field_sha256"])
        self.assertAlmostEqual(ctl["direct_harmonic"]["cc_mm"], sections["after"]["full_cc_mm"], places=9)
        self.assertAlmostEqual(ctl["selected"]["paraxial_focus_offset_nm"],
                               ctl["unshaped_matched_focus"]["paraxial_focus_offset_nm"], places=4)

    def test_paired_fine_grid_and_model_checks_conserve_current(self):
        root = fit.ROOT / "large_angle_objective"
        for variant in ("grid", "phase_spread", "higher_order"):
            report = load_profile(root / (variant+".json"))
            a, b = report["before"], report["after"]
            self.assertEqual(a["channels"], b["channels"])
            self.assertEqual(b["modes"], 64)
            self.assertEqual(a["rays"], b["rays"])
            self.assertAlmostEqual(a["sample_pA"], b["sample_pA"], places=7)
            for key in ("d50_nm", "d95_nm", "third_harmonic_fraction"):
                self.assertLess(b[key], a[key])
            for cut in ("0.50", "0.75", "1.00"):
                for key in ("fraction", "peak_pA_nm2"):
                    self.assertLess(b["tails"][cut][key], a["tails"][cut][key])
            for key, folder in (("before", "previous"), ("after", "validation")):
                trace = load_profile(root / folder / "result.json")
                self.assertEqual(trace["landings_sha256"], report[key]["landings_sha256"])
                self.assertEqual(trace["C2_transmitted"], report[key]["rays"])
                self.assertEqual(trace["fixed_current_validation"]["column_waists"], 5)
                self.assertLess(abs(report[key]["alpha95_mrad"]-35.), 1.)

    def test_field_design_has_four_independent_zero_mean_controls(self):
        self.assertEqual(np.linalg.matrix_rank(fit.WALL_MODES), 4)
        np.testing.assert_array_equal(fit.WALL_MODES.sum(axis=1), 0.)
        prior = load_profile(fit.ROOT / "large_angle_flux/proposal.json")
        path = fit.ROOT / "large_angle_objective"
        cfg, selected = (load_profile(path / f"{key}.json") for key in ("checkpoint", "proposal"))
        spec = selected["objective_field"]
        self.assertEqual(specification(spec["wall_delta_T"]), spec)
        self.assertEqual(cfg["objective_field"], spec)
        self.assertEqual(cfg["cc_correction"], selected["cc_correction"])
        self.assertEqual(prior["field_sha256"], cfg["baseline_field_sha256"])
        for name in ("foil_diameter_um", "c1_diameter_um", "mode", "geometry", "reference"):
            self.assertEqual(selected[name], prior[name])
        for key in ("C1", "C2"):
            self.assertEqual(selected["lenses_A"][key], prior["lenses_A"][key])
        self.assertEqual(set(cfg["starting_A"]), set(fit.SCALES))
        packs = [v for k, v in selected["current_A"].items() if k.startswith("objective_lens/")]
        self.assertEqual(packs, [selected["lenses_A"]["OL"]]*2)

    def test_direct_solution_orientation_and_units(self):
        z = np.array([1.594, 1.596, 1.5992])
        r = np.array([0., .000144, .001*WALL_MM])
        w = np.array([1., 2., -6., 1., 2.])
        field = objective_control._direct(z, r, 8, w)
        br, bz = continuation(z*1000., r*1000., w)
        np.testing.assert_allclose(field[:, :, 0, 0], br)
        np.testing.assert_allclose(field[:, :, 2, 1], br)
        np.testing.assert_allclose(field[:, :, 6, 1], -br)
        np.testing.assert_allclose(field[:, :, 5, 2], bz)
        table = dict(radii_m=r, objective_field=specification(w))
        block = np.zeros((5, *field.shape[1:]))
        add_at_nodes(table, np.r_[1.41, 1.42, z[:1]], block[:3])
        add_at_nodes(table, z[1:], block[3:])
        np.testing.assert_array_equal(block[:2], 0.)
        np.testing.assert_allclose(block[2:], field)

    def test_phase_spread_uses_canonical_gradient(self):
        # q = (2u+v, 3v), S = (u+v)^2. Solve J^T x = grad(S).
        q = np.zeros((2, 2, 2))
        q[1, 0] = [2., 0.]
        q[0, 1] = [1., 3.]
        phase = np.zeros((3, 3))
        phase[2, 0], phase[1, 1], phase[0, 2] = 1., 2., 1.
        uv = np.array([[.1, .2], [-.15, -.1], [.5, -.5]])
        t = uv.sum(axis=1)
        np.testing.assert_allclose(_stationary_positions(phase, q, uv), np.c_[t, t/3])

    def test_shape_direction_and_angle_do_not_invert_sign(self):
        n = fit.DRIVES+4
        dc, da = np.eye(n)[-1], np.eye(n)[-2]
        def merit(xy, jac):
            return np.zeros(1), np.zeros((1, n))
        step, _, _ = fit._solve_change(np.zeros((2, 4)), np.zeros((2, 4, n)), np.full(2, .5),
                                       merit, da, dc, -.019, .15, np.eye(n)*1.e-6, False)
        self.assertAlmostEqual(dc @ step, -.019)
        self.assertAlmostEqual(da @ step, .15)
        np.testing.assert_array_equal(step[:-2], 0.)

    def test_halo_adjoint(self):
        axis = np.arange(-60, 60)*.016
        rng = np.random.default_rng(913)
        x = rng.uniform(.2, 2., size=(len(axis), len(axis)))
        x /= x.sum()
        direction = rng.normal(size=x.shape)/x.size
        function = flux_wave._image_cost(axis, [.21, .7, .32, .48, .25, .61, 4., 6.])
        h = 1.e-5
        delta = (function(x+h*direction)[0]-function(x-h*direction)[0])/(2*h)
        self.assertAlmostEqual(delta, np.sum(direction*function(x)[1]), places=7)
