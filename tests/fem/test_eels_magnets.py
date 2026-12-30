"""Physical sections, finite element drives and harmonic continuation."""

from __future__ import annotations

import json
import unittest

import numpy as np
from scipy.constants import mu_0

from temsim.fem import eels_magnets as magnets


class EELSMagnetTests(unittest.TestCase):
    def test_prism_winding_windows_and_shared_returns(self):
        sections = {p.key: p for p in magnets.sections("prism")}
        self.assertEqual(len(sections), 8)
        for row in ("upper", "lower"):
            left, right = (sections[f"coil_{row}_{side}"] for side in ("left", "right"))
            self.assertEqual(left.turns, 180)
            self.assertEqual(left.turns, -right.turns)
            for wire in (left, right):
                x, y = np.abs(wire.xy_mm).T
                self.assertTrue(np.all((33 < x) & (x < 70) & (32 < y) & (y < 62)))
            back = sections["pole_" + row].xy_mm
            for side in ("left", "right"):
                shared = set(map(tuple, back)) & set(map(tuple, sections["return_" + side].xy_mm))
                self.assertEqual(len(shared), 2)
        self.assertFalse(left.xy_mm.flags.writeable)

    def test_m12_drive_signs_and_zero_net_current(self):
        for kind, order in (("quad", 2), ("sext", 3)):
            parts = magnets.sections(kind)
            self.assertEqual(sum(p.material == "iron" for p in parts), 12)
            self.assertEqual(sum(p.material == "copper" for p in parts), 24)
            for k in range(12):
                pole, plus, minus = parts[3 * k : 3 * k + 3]
                self.assertAlmostEqual(plus.turns, 36 * np.sin(order * k * np.pi / 6))
                self.assertEqual(plus.turns, -minus.turns)
                self.assertAlmostEqual(np.linalg.norm(pole.xy_mm[[0, -1]].mean(axis=0)), 7.5)
                self.assertLess(np.max(np.linalg.norm(pole.xy_mm, axis=1)), 35.0)

    def test_malformed_sections_and_domains_are_rejected(self):
        with self.assertRaises(ValueError):
            magnets.solve_magnet("quad", -1)
        with self.assertRaises(ValueError):
            magnets.sections("dipole")
        with self.assertRaises(ValueError):
            magnets.part_sections(
                "quad", dict(mechanical_bore_radius_mm=4.0, mechanical_outer_radius_mm=35.0)
            )
        part = dict(
            prism_radius_mm=135.0,
            pole_gap_mm=30.0,
            radial_clear_half_width_mm=30.0,
            prism_radial_field_index=0.08,
        )
        with self.assertRaises(ValueError):
            magnets.part_sections("prism", dict(part, pole_gap_mm=60.0))
        pole = magnets.part_sections("prism", dict(part, pole_gap_mm=28.0))[0]
        self.assertAlmostEqual(pole.xy_mm[:2, 1].mean(), 14.0)

    def test_fem_ampere_turns_and_gradient_direction(self):
        prism = magnets.solve_magnet("prism")
        c = prism.coeff_t_per_a
        # A two-coil gap with very high permeability has B ≈ mu0 * 2NI / gap.
        self.assertAlmostEqual(c[0] / (mu_0 * 360 / 0.03), 1.0, delta=0.03)
        self.assertAlmostEqual(-135 * c[1] / c[0], 0.08, delta=0.002)
        self.assertGreater(float(prism.field(-8.0, 0.0)[1]), float(prism.field(8.0, 0.0)[1]))
        with self.assertRaises(ValueError):
            prism.field(0.0, np.nan)
        x, y, bx, by = prism.grid(101)
        self.assertEqual(bx.shape, (len(y), len(x)))
        self.assertTrue(np.isfinite(bx + by).all())
        self.assertAlmostEqual(by[50, 50] / c[0], 1.0, delta=0.001)

    def test_coarse_and_refined_magnets_agree_on_bore_gain_and_direct_field(self):
        for degree, kind in enumerate(("prism", "quad", "sext")):
            coarse, fine = (magnets.solve_magnet(kind, level) for level in (0, 1))
            self.assertGreater(fine.report()["mesh_triangles"], coarse.report()["mesh_triangles"])
            self.assertAlmostEqual(
                fine.coeff_t_per_a[degree] / coarse.coeff_t_per_a[degree], 1.0, delta=1.0e-4
            )
            for magnet in (coarse, fine):
                data = magnet.report()
                json.dumps(data, allow_nan=False)
                self.assertEqual(data["inputs_sha256"], magnets.inputs_sha256())
                self.assertLess(abs(data["net_ampere_turns"]), 1.0e-7)
                self.assertLess(data["relative_residual"], 1.0e-8)
                self.assertLess(data["max_error_over_ring_peak"], 0.01)
                coeff = magnet.coeff_t_per_a
                self.assertGreater(coeff[degree], 0.0)
                self.assertTrue(np.all(coeff[:degree] == 0.0))
                if degree:
                    # A twelve-pole iron geometry introduces aliases absent
                    # from a pure analytical multipole field.
                    self.assertGreater(abs(coeff[10 - degree]), 0.0)
                r = 0.6 * data["expansion_radius_mm"]
                z = r * np.exp(2j * np.pi * np.arange(59) / 59)
                bx, by = magnet.field(z.real, z.imag)
                fit = np.polynomial.polynomial.polyval(z, coeff)
                self.assertLess(np.linalg.norm(by + 1j * bx - fit) / np.linalg.norm(fit), 0.003)

    def test_taper_changes_the_solved_field_and_the_basis_identity(self):
        kind, spec, assembly = magnets._inputs("prism")
        flat = assembly.replace(b"prism_radial_field_index = 0.08", b"prism_radial_field_index = 0.0")
        no_taper = magnets._solve(kind, spec, flat, 0)
        tapered = magnets.solve_magnet(kind)
        self.assertNotEqual(no_taper.report()["inputs_sha256"], tapered.report()["inputs_sha256"])
        self.assertLess(abs(no_taper.coeff_t_per_a[1]), 0.005 * abs(tapered.coeff_t_per_a[1]))
        self.assertAlmostEqual(tapered.coeff_t_per_a[0] / no_taper.coeff_t_per_a[0], 1.0, delta=0.005)
