"""Physical controls and mode branches of the FEM illumination design."""
import unittest

import numpy as np

from temsim.fem.condenser_feedback import adjust, minimum_position
from temsim.fem.coupled_condenser import coupled_defaults, coordinated_currents, drive_basis
from temsim.fem.illumination import (
    Condenser, LENSES, MODE_REPORT, compose_field, effective_source_mm, read_lenses, restrict_aperture,
    set_lenses, split_defaults,
)
from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.fem.relay import trial_currents
from temsim.fem.split_condenser import SplitCondenser
from temsim.fem.window_study import WindowStudy
from temsim.paths import bundled_root
from tools.nanoprobe_total_field.focus_control import focus_offset


class IlluminationTests(unittest.TestCase):
    def test_installed_presets_match_the_saved_weighted_traces(self):
        root = bundled_root() / "docs/nanoprobe/data/installed_c12"
        for mode, count in (("nano_probe", 4), ("nano_probe_large_angle", 5), ("micro_probe", 6)):
            with self.subTest(mode=mode):
                report = load_profile(root / mode / "result.json")
                plan = report["illumination"]
                self.assertEqual(plan, load_profile(root / mode / "proposal.json"))
                self.assertEqual(plan["geometry"], "installed")
                self.assertIsNone(plan["split"])
                self.assertEqual(plan["field_sha256"], report["field_sha256"])
                self.assertEqual(plan["lenses_A"], read_lenses(plan["current_A"]))
                fit = plan["coupled"]
                self.assertEqual((fit["spot_mm"], fit["second_mm"], fit["foil_gain"],
                                  plan["foil_diameter_um"]), coupled_defaults(mode))
                self.assertEqual(fit["achieved_mm"], fit["beam_iterations"][-1]["measured_mm"])
                self.assertAlmostEqual(fit["achieved_mm"][0], fit["spot_mm"], delta=.003)
                if fit["second_mm"] is not None:
                    self.assertAlmostEqual(fit["achieved_mm"][1], fit["second_mm"], delta=.1)
                else:
                    self.assertAlmostEqual(fit["predicted_foil_gain"], fit["foil_gain"])
                self.assertEqual(report["gun_crossovers"]["status"], "PASS")
                column = report[MODE_REPORT[mode]]
                self.assertEqual(column["status"], "PASS")
                self.assertEqual(sum(len(v["waist_z_mm"]) for v in column["intervals"].values()), count)
                if mode == "nano_probe_large_angle":
                    self.assertEqual(plan["focus_calibration"]["distinct_training_rays"], report["sample"])
                    self.assertGreater(report["geometric_probe"]["alpha95_mrad"], 30.)

    def test_common_support_interpolation_and_rank_deficiency(self):
        z = np.array([548., 548.7, 549.1, 550., 551.])
        slopes = np.array([[1., 0.], [-1., 0.], [0., -1.], [0., 1.], [100., 0.]])
        xy = slopes[:, None, :]*(z[None, :, None]-549.21) + [4., -5.]
        xy[-1, 0] = np.nan
        xy[-1, 1:] = 100.
        self.assertAlmostEqual(minimum_position(z, xy, np.arange(1., 6.)), 549.21)
        with self.assertRaisesRegex(ValueError, "Too few"):
            minimum_position(z, xy, np.array([0., 0., 1., 1., 1.]))
        with self.assertRaisesRegex(ValueError, "cannot be separated"):
            drive_basis(np.array([[1., 2.], [2., 4.]]), np.ones(2))

    def test_signed_series_currents_move_together(self):
        keys = ("objective_lens/physical-pack-4", "objective_lens/physical-pack-5")
        original = {keys[0]: -12., keys[1]: -12., "qpolx": -.2}
        changed = set_lenses(original, {"OL": 3.5})
        self.assertEqual(changed, {keys[0]: 3.5, keys[1]: 3.5, "qpolx": -.2})
        self.assertEqual(original[keys[0]], -12.)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            set_lenses(original | {keys[1]: 12.}, {"OL": 1.})
        for bad in ({"C1": 1.}, {"OL": np.inf}, {"OL": True}, {"missing": 0.}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                set_lenses(original, bad)

    def test_backproject_only_paraxial_gun_exits(self):
        slopes = 1.e-4*np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [0, 0], [4, 4]])
        exits = np.zeros((len(slopes), 10))
        exits[:, 2], exits[:, 5] = .45, 3.
        exits[:, 3:5] = slopes*exits[:, 5:6]
        exits[:, :2] = (.45-.071)*slopes
        exits[-1, :2] = (.45-.145)*slopes[-1]
        self.assertAlmostEqual(effective_source_mm(exits), 71.)
        with self.assertRaisesRegex(ValueError, "angular support"):
            effective_source_mm(exits[2:])

    def test_insert_only_narrows_the_resolved_c2_intervals(self):
        grid = np.arange(6)*.001
        mesh = dict(z=grid, radius=1.e-6*np.array([9., 50., 22., 50., 80.]))
        foil = dict(key="C2", inner_m=50.e-6, start_m=grid[1], stop_m=grid[4])
        self.assertEqual(restrict_aperture(mesh, foil, None), 100.)
        self.assertEqual(restrict_aperture(mesh, foil, 60.), 60.)
        np.testing.assert_allclose(mesh["radius"]*1.e6, [9., 30., 22., 30., 80.])
        for diameter in (0., -1., np.nan, 101.):
            with self.subTest(diameter=diameter), self.assertRaises(ValueError):
                restrict_aperture(mesh, foil, diameter)
        with self.assertRaisesRegex(ValueError, "both faces"):
            restrict_aperture(mesh, dict(foil, start_m=.0012), 50.)

    def test_tangent_focus_sign_current_and_centroid(self):
        # The X pair focuses 10 nm downstream, the brighter Y pair at 20 nm.
        slopes = .01*np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
        positions = -1.e-9*slopes*np.array([10., 20.])
        weights = [1., 1., 3., 3.]
        for sign in (1., -1.):
            states = np.column_stack((sign*positions, slopes)) + [2.e-9, -3.e-9, .02, -.01]
            self.assertAlmostEqual(focus_offset(states, weights), sign*17.5)
        with self.assertRaisesRegex(ValueError, "parallel"):
            focus_offset(np.zeros((4, 4)), weights)
        with self.assertRaisesRegex(ValueError, "positively weighted"):
            focus_offset(states, [1., 1., 0., 1.])


class SplitCondenserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())
        cls.table = load_bore_table(cls.profile, "column")
        cls.study = WindowStudy(cls.profile, cls.table)
        cls.split = SplitCondenser(cls.profile, cls.table, pitch_mm=1.)
        request = load_profile(input_file(cls.profile, "electrodes"))["request"]
        foil, = (r for r in request["rings"] if r["key"] == "condenser_aperture_2")
        cls.planes = dict(energy_ev=request["high_tension_v"], foil_mm=500*(foil["start_m"]+foil["stop_m"]),
                          surface_mm=cls.profile["specimen_upper_surface_z_mm"])
        cls.radius_mm = foil["inner_m"]*1000.

    @classmethod
    def tearDownClass(cls):
        del cls.table, cls.study, cls.split

    def test_original_gap_has_two_independent_controls_on_each_branch(self):
        model = Condenser(self.study, self.table, None, 70.97082986,
                          radius_mm=self.radius_mm, **self.planes)
        original = model.nominal.copy()
        for mode in ("nano_probe", "micro_probe", "nano_probe_large_angle"):
            spot, second, gain, _ = coupled_defaults(mode)
            values, plan = coordinated_currents(model, mode)
            self.assertGreater(plan["condition_number"], 800.)
            self.assertLess(plan["condition_number"], 1100.)
            for delta1, delta2 in ((.001, 0.), (0., .0001 if second is None else .01)):
                with self.subTest(mode=mode, move=(delta1, delta2)):
                    request = (dict(foil_gain=gain+delta2) if second is None
                               else dict(second_mm=second+delta2))
                    v, new = coordinated_currents(model, mode, spot_mm=spot+delta1, **request)
                    targets = [spot+delta1]
                    if second is None:
                        self.assertAlmostEqual(new["predicted_foil_gain"], gain+delta2, places=7)
                    else:
                        targets.append(second+delta2)
                    np.testing.assert_allclose(new["predicted_images_mm"], targets, rtol=0., atol=1.e-6)
                    predicted = np.array(plan["differential_currents_a_per_target"]) @ [delta1, delta2]
                    np.testing.assert_allclose([v[k]-values[k] for k in ("C1", "C2")], predicted,
                                               rtol=.01, atol=.0002)
                    self.assertEqual({k for k in v if v[k] != values[k]}, {"C1", "C2"})
        self.assertEqual(model.nominal, original)
        with self.assertRaisesRegex(ValueError, "foil gain"):
            coordinated_currents(model, "nano_probe", second_mm=709.)
        with self.assertRaisesRegex(ValueError, "intervals"):
            coordinated_currents(model, "micro_probe", second_mm=810.)

    def test_feedback_remeasures_and_preserves_requested_coordinates(self):
        model = Condenser(self.study, self.table, None, 70.97082986,
                          radius_mm=self.radius_mm, **self.planes)
        values, plan = coordinated_currents(model, "micro_probe")

        class Response:
            @staticmethod
            def measure(currents, first, second):
                images = model.predict(currents)["crossings_mm"][:2]
                return np.array(images)-[.02, 12.]

        adjusted, record = adjust(model, "micro_probe", Response(), values, plan)
        targets = [plan["spot_mm"], plan["second_mm"]]
        np.testing.assert_allclose(record["achieved_mm"], targets, atol=.001)
        np.testing.assert_allclose(record["pencil_inputs_mm"], np.add(targets, [.02, 12.]), atol=.001)
        self.assertEqual(len(record["beam_iterations"]), 2)
        self.assertEqual(targets, [record["spot_mm"], record["second_mm"]])
        self.assertNotEqual(adjusted["C2"], values["C2"])

    def test_linear_superposition_and_flux_at_the_two_edges(self):
        info = self.split.summary()
        solution = load_profile(input_file(self.profile, "solution_receipt"))
        self.assertEqual(info["relative_permeability"], solution["linear_relative_permeability"]["armco_pure_iron"])
        self.assertIn("midplate", info["section_local_zr_mm"])
        self.assertLess(max(info["residuals"]), 1.e-7)
        np.testing.assert_allclose(info["peaks_mm"], [500., 650.], atol=1.)
        currents = set_lenses(self.study.currents, {"C1": -8., "C2": 3.})
        mixed = compose_field(self.study, currents, self.split)["polar_field_T"]
        expected = -8.*self.split.axial(1., 0.) + 3.*self.split.axial(0., 1.)
        lo, hi = self.split.span.start, self.split.span.stop
        np.testing.assert_allclose(mixed[lo:hi, 0, 0, 2], expected[lo:hi])
        self.assertFalse(mixed[:lo].any())
        np.testing.assert_array_equal(mixed[hi:], self.table["polar_field_T"][hi:])
        self.assertLess(self.split.z[hi-1]*1000., self.planes["foil_mm"])
        # The derivative of the window contributes a radial field one node
        # beyond each end of the nonzero axial field.
        for i in (lo, hi-1):
            self.assertFalse(mixed[i, ..., 2].any())
            self.assertTrue(mixed[i, ..., :2].any())
        with self.assertRaisesRegex(ValueError, "Zero both"):
            self.split.apply(self.table, 1., 1.)
        with self.assertRaisesRegex(ValueError, "grid"):
            self.split.apply(dict(self.table, z_m=self.split.z+.001), 1., 1.)

    def test_round_projection_never_silently_removes_powered_multipoles(self):
        settings = self.study.currents
        with self.assertRaisesRegex(ValueError, "split"):
            compose_field(self.study, settings, round_only=True)
        with self.assertRaisesRegex(ValueError, "powered multipoles"):
            compose_field(self.study, settings, self.split, round_only=True)
        round_settings = {k: v if k.partition("/")[0] in LENSES.values() else 0. for k, v in settings.items()}
        projected = compose_field(self.study, round_settings, self.split, round_only=True)
        field = projected["polar_field_T"]
        half = field.shape[2]//2
        for j in range(0, len(field), 128):
            block = field[j:j+128]
            np.testing.assert_allclose(block[:, :, :half, :2], -block[:, :, half:, :2], atol=1.e-12)
            np.testing.assert_array_equal(block[:, :, :half, 2], block[:, :, half:, 2])

    def test_zoom_keeps_the_intermediate_image_branch_and_specimen_focus(self):
        trial = load_profile(bundled_root() / "docs/nanoprobe/data/relay_screen_trial.json")
        nominal = read_lenses(self.study.currents | trial_currents(self.profile, trial))
        for mode, count in (("nano_probe", 0), ("nano_probe_large_angle", 1)):
            with self.subTest(mode=mode):
                spot, aperture, target = split_defaults(mode)
                radius = self.radius_mm if aperture is None else aperture*.0005
                model = Condenser(self.study, self.table, self.split, 70.97083, radius_mm=radius, **self.planes)
                model.nominal = nominal
                initial = model.propose(mode, spot_mm=spot)
                adjusted = model.zoom(initial, target)
                predicted = model.predict(adjusted)
                self.assertEqual(adjusted["C1"], initial["C1"])
                for lens in ("C2", "C3"):
                    self.assertNotAlmostEqual(adjusted[lens], initial[lens])
                self.assertAlmostEqual(predicted["edge_mrad"], target, delta=.01)
                self.assertAlmostEqual(predicted["focus_offset_nm"], 0., delta=.1)
                roots = predicted["crossings_mm"]
                self.assertAlmostEqual(roots[0], spot, delta=.2)
                self.assertEqual(sum(self.planes["foil_mm"] < z < 830. for z in roots), count)
                with self.assertRaisesRegex(ValueError, "positive"):
                    model.zoom(initial, 0.)

    def test_microprobe_is_collimated_and_rejects_a_convergent_target(self):
        model = Condenser(self.study, self.table, self.split, 70.97083, radius_mm=self.radius_mm, **self.planes)
        micro = model.propose("micro_probe")
        self.assertEqual(micro["OL"], model.nominal["OL"])
        self.assertAlmostEqual(model.path(micro)[-1, 1], 0., delta=1.e-10)
        self.assertIsNone(model.predict(micro)["focus_offset_nm"])
        with self.assertRaisesRegex(ValueError, "parallel"):
            model.propose("micro_probe", angle_mrad=20.)
