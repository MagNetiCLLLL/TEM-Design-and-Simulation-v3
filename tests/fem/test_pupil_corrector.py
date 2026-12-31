"""Static calibration, causal placement, flux and archived independent launches."""

import json
import unittest
from hashlib import sha256
from unittest.mock import patch

import numpy as np

from temsim.fem.probe_screen import legacy_screen
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.pupil_corrector import PlateColumn, REST_EV, kick, powers, response, slit_mask
from temsim.physics.fem_source_sampling import landing_metrics
from temsim.paths import bundled_root
from tools.nanoprobe_total_field import hybrid_probe as study


class PupilTests(unittest.TestCase):
    def test_slit_uses_absolute_energy_before_column(self):
        energies = np.array([300000.21, 300000.35, 300000.48, 300000.8])
        exits = np.zeros((4, 10))
        exits[:, 5] = np.sqrt(energies * (energies + 2 * REST_EV)) / REST_EV
        np.testing.assert_array_equal(slit_mask(exits, study.BAND), [False, True, True, False])
        np.testing.assert_array_equal(slit_mask(exits, None), np.ones(4, bool))
        with self.assertRaises(ValueError):
            slit_mask(exits, [300000.6, 300000.3])

    def test_phase_gradient_has_correct_scale_and_orientation(self):
        # A one-cycle x ramp across one radius changes sin(theta_x) by lambda/R.
        r = 50.0e-6
        states = np.array([[r / 2, 0.0, 0.0, 0.01], [0.0, r / 2, 0.05, 0.0]])
        basis = response(states, np.full(2, 300000.0), r, 6)
        self.assertEqual(powers(6)[-1], (6, 0))
        self.assertEqual(basis.shape, (2, 2, 27))
        impulse = basis[:, :, powers(6).index((1, 0))] * (2.0 * np.pi)
        np.testing.assert_allclose(impulse[:, 0], 1.9687489e-12 / r, rtol=2e-6)
        np.testing.assert_allclose(impulse[:, 1], 0.0)
        before = states.copy()
        shifted = kick(states, impulse)
        restored = kick(shifted, -impulse)
        np.testing.assert_allclose(restored, states, atol=1.0e-16)
        np.testing.assert_array_equal(states, before)
        with self.assertRaises(ValueError):
            kick(states, [1.0, 0.0])
        with self.assertRaises(ValueError):
            response(states, np.full(2, 300000.0), r / 3, 6)

    def test_calibration_is_one_static_function_of_position(self):
        obj = PlateColumn.__new__(PlateColumn)
        rng = np.random.default_rng(106)
        obj.at = np.zeros((220, 4))
        obj.radius, obj.stop_m = 50e-6, 0.7651
        obj.at[:, :2] = rng.uniform(-0.7, 0.7, (220, 2)) * obj.radius
        obj.energy = np.full(len(obj.at), 300000.0)
        obj.active = np.arange(len(obj.at))
        truth = np.arange(len(powers(6)), dtype=float) / 9.0
        known = response(obj.at, obj.energy, obj.radius, 6) @ truth

        def trace(impulse, keep_paths):
            landing = obj.at.copy()
            landing[:, :2] = ((0.0 if impulse is None else impulse) - known) * 0.002
            return landing, np.full(len(landing), -1)

        with patch.object(obj, "_downstream", side_effect=trace):
            settings = obj.calibrate(np.ones(len(obj.at)))
        np.testing.assert_allclose(settings["phase_rad"], truth, atol=2.0e-11)

    def test_reject_calibration_scrambles_and_stale_settings(self):
        profile = load_profile(default_fem_profile())
        point = load_profile(default_fem_profile().with_name("plate-design.json"))
        table = {"field_sha": point["field_sha256"]}

        def mesh(seed):
            return {"population": {"runs": [{"seed": seed}]}}

        study.validate_design(point, profile, table, mesh(711))
        with self.assertRaisesRegex(ValueError, "independent"):
            study.validate_design(point, profile, table, mesh(point["calibration"]["seed"]))
        point["excitation"]["gun_lens_voltage_kv"] += 0.1
        with self.assertRaisesRegex(ValueError, "match"):
            study.validate_design(point, profile, table, mesh(811))

    def test_bundled_current_and_closure(self):
        folder = default_fem_profile().parent
        data = bundled_root() / "docs/nanoprobe/data"
        review = load_profile(data / "plate_validation.json")
        self.assertEqual(sha256((folder / "probe.npz").read_bytes()).hexdigest(), review["probe_sha256"])
        check = load_profile(data / "plate_sensitivity.json")
        path = folder / "plate-landings.npz"
        self.assertEqual(sha256(path.read_bytes()).hexdigest(), check["landings_sha256"])
        with np.load(path, allow_pickle=False) as rays:
            metrics = landing_metrics(rays["end"], rays["current_uA"], rays["parent_ids"])
            self.assertEqual(len(np.unique(rays["ray_ids"])), metrics["sample"])
            self.assertTrue(np.all(np.abs(rays["energy_eV"] - 300000.4) <= 0.1 + 1.0e-6))
        with np.load(folder / "probe.npz", allow_pickle=False) as probe:
            meta = json.loads(str(probe["metadata_json"]))
            self.assertEqual(meta["design"], load_profile(folder / "plate-design.json"))
            for key in ("intensity", "far_field"):
                self.assertAlmostEqual(probe[key].sum() * 1e6, metrics["sample_pA"], places=8)
            for key in ("d95_nm", "rms_radius_nm", "alpha95_mrad"):
                self.assertAlmostEqual(meta["geometric_probe"][key], metrics[key], places=10)
            self.assertIsNone(meta["wave"]["pupil_edge_mrad"])
            self.assertGreater(meta["wave"]["d95_nm"], metrics["d95_nm"])
        seen = set()
        for name, row in review["runs"].items():
            self.assertEqual(legacy_screen(row), row["screen"])
            self.assertEqual(row["screen"]["topology_status"], "PASS")
            self.assertEqual(row["screen"]["status"], "PASS" if name.startswith("run") else "FAIL")
            self.assertEqual(
                row["design_sha256"], sha256((folder / "plate-design.json").read_bytes()).hexdigest()
            )
            if name.startswith("run"):
                seeds = {r["seed"] for r in row["source_sampling"]["runs"]}
                self.assertFalse(seeds & seen)
                seen.update(seeds)
                self.assertAlmostEqual(row["wave"]["sample_pA"], row["sample_nA"] * 1000, places=8)


if __name__ == "__main__":
    unittest.main()
