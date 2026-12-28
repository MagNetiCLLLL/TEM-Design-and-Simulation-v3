"""Current-preserving FEM search, constrained steps and intensity adjoint."""
import unittest

import numpy as np
from scipy import fft

from temsim.fem.profiles import load_profile
from temsim.paths import bundled_root
from temsim.physics.fei_tip_transport import REST_EV
from tools.nanoprobe_total_field import cc_sections, flux_fit, flux_wave


DATA = bundled_root() / "docs/nanoprobe/data"


class FluxFitTests(unittest.TestCase):
    def test_fixed_illumination_and_winding_checkpoint(self):
        base = load_profile(DATA / "large_angle_cc/proposal.json")
        cfg = load_profile(DATA / "large_angle_flux/checkpoint.json")
        new = load_profile(DATA / "large_angle_flux/proposal.json")
        for key in ("c1_diameter_um", "foil_diameter_um", "geometry", "reference", "mode"):
            self.assertEqual(base[key], new[key])
        self.assertEqual(new["foil_diameter_um"], 2.85)
        self.assertTrue(new["cc_correction"]["preserve_current"])
        self.assertEqual(new["cc_correction"]["baseline_field_sha256"], base["field_sha256"])
        for key in ("C1", "C2"):
            self.assertEqual(new["lenses_A"][key], base["lenses_A"][key])
        start, joint = [np.array([cfg[name][k] for k in flux_fit.SCALES]) for name in ("starting_A", "joint_A")]
        result = flux_fit._mix(start, joint, cfg["mix_fraction"], cfg["objective_trim_A"])
        self.assertEqual(flux_fit._settings(base["current_A"], result), new["current_A"])
        with self.assertRaises(ValueError):
            flux_fit._mix(start, joint, -1., 0.)

    def test_pencils_do_not_add_any_source_current(self):
        gun = np.zeros((8, 6))
        gun[:, 2] = .45
        gun[:, 0] = np.linspace(-20.e-6, 20.e-6, 8)
        gun[:, 3] = gun[:, 0]/.38
        gun[:, 5] = 1.
        rays = gun, np.arange(8), np.ones(8)*.8, np.arange(8)//2
        (augmented, ids, current, parents), shape = flux_fit._with_pencils(rays, .45)
        self.assertEqual(shape, (5, 3, 8, 4))
        np.testing.assert_array_equal(ids, np.arange(len(current)))
        self.assertEqual(len(parents), len(current))
        np.testing.assert_array_equal(current[:8], rays[2])
        self.assertTrue((current[8:] == 0.).all())
        test = augmented[8:]
        np.testing.assert_array_equal(test[::2, :2], -test[1::2, :2])
        u2 = np.sum(test[:, 3:6]**2, axis=1)
        energies = REST_EV*u2/(np.sqrt(1.+u2)+1.)
        np.testing.assert_allclose(energies, np.repeat(300000.+np.arange(-2, 3)*.125, 24), rtol=0., atol=1.e-8)

    def test_section_differences_partition_the_energy_perturbation(self):
        z = np.array([.45, .6, .73, .99, 1.2, 1.58])
        cuts = cc_sections._partition(z, [598., 988.])
        np.testing.assert_array_equal(cuts, [0, 1, 3, 5])
        with self.assertRaises(ValueError):
            cc_sections._partition(z, [990., 599.])
        offsets = cc_sections._block_offsets(3)
        np.testing.assert_array_equal(offsets[:-1].sum(axis=0), offsets[-1])
        np.testing.assert_array_equal(offsets[:, :, 2], 0.)
        np.testing.assert_array_equal(np.count_nonzero(offsets[:-1, :, 0], axis=0), np.ones(3))

    def test_independent_cc_steps_and_axial_sensitivity_close(self):
        sections = load_profile(DATA / "large_angle_flux/cc_sections.json")
        replay = load_profile(DATA / "large_angle_flux/cc_convergence.json")
        self.assertEqual((replay["launches"], replay["seed"]), (262144, 69847))
        self.assertEqual(replay["steps"][0]*2, replay["steps"][1])
        for key, plan in (("before", "cc"), ("after", "flux")):
            field = load_profile(DATA / f"large_angle_{plan}/proposal.json")["field_sha256"]
            self.assertEqual(sections[key]["field_sha256"], field)
            self.assertEqual(replay[key]["field_sha256"], field)
            self.assertAlmostEqual(sections[key]["full_cc_mm"], replay[key]["original"]["cc_mm"], places=9)
            self.assertAlmostEqual(sum(sections[key]["partial_cc_mm"]), sections[key]["full_cc_mm"], places=7)
            self.assertLess(abs(replay[key]["step_change_mm"]), 1.e-6)
        for grid in ("original", "refined"):
            self.assertLess(abs(replay["after"][grid]["cc_mm"]), abs(replay["before"][grid]["cc_mm"]))

    def test_signed_cc_constraint_after_preconditioning(self):
        rng = np.random.default_rng(2026)
        raw = rng.normal(size=(15, 15))
        dc = rng.normal(size=15)
        target = -.0038
        bias, tangent = flux_fit._tangent(raw.T @ raw+np.eye(15), dc, target)
        self.assertAlmostEqual(dc @ (bias+tangent @ rng.normal(size=14)), target, places=12)
        with self.assertRaises(ValueError):
            flux_fit._tangent(np.eye(15), np.zeros(15), target)

    def test_wave_adjoint_matches_centered_differences(self):
        rng = np.random.default_rng(917)
        n = 48
        shape = (3, n, n)
        ids = rng.choice(np.prod(shape), 1200, replace=False)
        amplitude = rng.uniform(.5, 1., len(ids))
        amplitude /= np.linalg.norm(amplitude)
        phase = rng.normal(size=(len(ids), 5))
        impulse = np.zeros(shape)
        impulse[:, 0, 0] = .7
        impulse[:, 2, 1] = [.02, .18, .21]
        impulse[:, -1, 3] = .3-impulse[:, 2, 1]
        objective = flux_wave._image_cost((np.arange(n)-n//2)*.016, [.27, 13., 1.4, .39, .32])
        adjoint = flux_wave._adjoint(shape, ids, amplitude, phase, fft.rfft2(impulse), objective)
        step = rng.normal(size=4)*.1
        h = 2.e-6
        numeric = [(adjoint(step+d)[0]-adjoint(step-d)[0])/(2.*h) for d in h*np.eye(len(step))]
        np.testing.assert_allclose(adjoint(step)[1], numeric, rtol=1.e-6, atol=1.e-8)
