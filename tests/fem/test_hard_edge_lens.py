import math
import unittest

import numpy as np

from temsim.physics.hard_edge_lens import (decay_length_mm, lens_windows, round_lens_gaps, window_mask,
                                           windowed_field)


def lens(key, centre, gap=10.0, bore=20.0):
    return dict(key=key, mechanical_profile="magnetic_lens_assembly", pole_gap_mm=gap, bore_diameter_mm=bore,
                optical_reference_local_z_mm=centre, local_start_z_mm=centre - 50, local_end_z_mm=centre + 50)


class HardEdgeLensTest(unittest.TestCase):
    def test_decay_length_follows_the_bessel_zero(self):
        self.assertAlmostEqual(decay_length_mm(10.0, 1e-3), math.log(1e3) * 10.0 / 2.404825557695773)
        self.assertAlmostEqual(decay_length_mm(10.0, 1e-3) / 10.0, 2.872, places=3)
        with self.assertRaises(ValueError):
            decay_length_mm(10.0, 1.0)

    def test_pole_children_define_the_gap(self):
        parts = [lens("l", 100.0),
                 dict(key="l_upper_pole", parent_key="l", local_start_z_mm=80, local_end_z_mm=96, mechanical_bore_diameter_mm=8),
                 dict(key="l_lower_pole", parent_key="l", local_start_z_mm=104, local_end_z_mm=120, mechanical_bore_diameter_mm=8)]
        self.assertEqual(round_lens_gaps(parts)["l"][:3], (96.0, 104.0, 4.0))

    def test_shared_cartridge_separator_is_the_gap_of_both_lenses(self):
        parts = [lens("c1", 50.0), lens("c2", 200.0),
                 dict(key="cart", mechanical_profile="c1_c2_pole_piece_cartridge", material_class="soft_magnetic",
                      magnetic_lens_keys=["c1", "c2"], mechanical_cartridge_spacer_start_local_z_mm=90.0,
                      mechanical_cartridge_spacer_end_local_z_mm=110.0, mechanical_cartridge_pole_keys=[])]
        gaps = round_lens_gaps(parts)
        self.assertEqual(gaps["c1"][:2], (90.0, 110.0))
        self.assertEqual(gaps["c2"][:2], (90.0, 110.0))

    def test_only_excited_sources_open_windows(self):
        parts = [lens("a", 100.0), lens("b", 300.0)]
        sources = {"a/pack": dict(kind="round", current_A=2.0), "b/pack": dict(kind="round", current_A=0.0)}
        windows = lens_windows(parts, sources, 450.0, 1e-3)
        self.assertEqual([w["source"] for w in windows], ["a/pack"])
        length = decay_length_mm(10.0, 1e-3)
        self.assertEqual(windows[0]["window_from_tip_mm"], [545.0 - length, 555.0 + length])

    def test_mask_is_hard_and_respects_shield_planes(self):
        windows = [dict(source="a", gap_from_tip_mm=[540.0, 560.0], window_from_tip_mm=[500.0, 600.0])]
        z = np.array([0.4, 0.449, 0.451, 0.55, 0.599, 0.601])
        np.testing.assert_array_equal(window_mask(z, windows), [0, 0, 0, 1, 1, 0])
        np.testing.assert_array_equal(window_mask(z, windows, [450.0]), [0, 0, 0, 1, 1, 0])
        shielded = window_mask(np.array([0.449, 0.451, 0.55]),
                               [dict(source="a", gap_from_tip_mm=[540.0, 560.0], window_from_tip_mm=[400.0, 600.0])],
                               [450.0])
        np.testing.assert_array_equal(shielded, [0, 1, 1])

    def test_scalar_positions_give_a_scalar(self):
        windows = [dict(source="a", gap_from_tip_mm=[540.0, 560.0], window_from_tip_mm=[500.0, 600.0])]
        self.assertEqual(window_mask(0.55, windows, [450.0]).shape, ())
        self.assertEqual(float(window_mask(0.3, windows, [450.0])), 0.0)

    def test_smoothing_ramps_outside_the_window_only(self):
        windows = [dict(source="a", gap_from_tip_mm=[540.0, 560.0], window_from_tip_mm=[500.0, 600.0])]
        mask = window_mask(np.array([0.495, 0.5, 0.605, 0.61]), windows, smoothing_mm=10.0)
        np.testing.assert_allclose(mask, [0.5, 1.0, 0.5, 0.0], atol=1e-12)

    def test_windowing_keeps_the_field_divergence_free_across_a_hard_edge(self):
        h, b0 = 0.25e-3, 0.5
        z = np.arange(12) * h
        r = np.linspace(0.0, 2e-3, 5)
        angles = np.arange(8) * 2 * np.pi / 8
        values = np.zeros((len(z), len(r), len(angles), 3))
        values[..., 2] = b0                       # uniform axial field, no radial part
        weights = np.zeros(len(z))
        weights[4:8] = 1.0                        # hard window over nodes 4..7
        lo, hi, field = windowed_field(values, z, r, angles, weights)
        self.assertEqual((lo, hi), (3, 9))        # the nodes just outside both edges carry the edge field
        np.testing.assert_array_equal(field[..., 2], values[lo:hi, ..., 2] * weights[lo:hi, None, None])
        radial = field[..., 0] * np.cos(angles) + field[..., 1] * np.sin(angles)
        azimuthal = -field[..., 0] * np.sin(angles) + field[..., 1] * np.cos(angles)
        np.testing.assert_allclose(azimuthal, 0.0, atol=1e-15)
        # Gauss's law over the entry edge (nodes 3 and 4, zero on both sides, trapezoid rule):
        # the radial flux leaving a cylinder of radius r balances the axial step,
        # integral B_r dz = -(r/2) * b0.
        entry = h * (radial[0] + radial[1])
        np.testing.assert_allclose(entry, -r[:, None] / 2 * b0 * np.ones(len(angles)), rtol=1e-12, atol=1e-18)
        exit_ = h * (radial[-2] + radial[-1])
        np.testing.assert_allclose(exit_, r[:, None] / 2 * b0 * np.ones(len(angles)), rtol=1e-12, atol=1e-18)
        np.testing.assert_array_equal(radial[2:4], 0.0)  # no edge field where the window is flat

    def test_windowing_needs_radii_from_the_axis(self):
        z = np.arange(4) * 1e-3
        values = np.zeros((4, 3, 4, 3))
        with self.assertRaises(ValueError):
            windowed_field(values, z, np.array([1e-4, 1e-3, 2e-3]), np.zeros(4), np.array([0, 1, 1, 0.0]))
        self.assertIsNone(windowed_field(values, z, np.array([0, 1e-3, 2e-3]), np.zeros(4), np.zeros(4)))

    def test_a_shield_plane_may_not_cut_a_gap(self):
        windows = [dict(source="a", gap_from_tip_mm=[540.0, 560.0], window_from_tip_mm=[500.0, 600.0])]
        with self.assertRaises(ValueError):
            window_mask(np.array([0.55]), windows, [550.0])


class SegmentedSleeveTest(unittest.TestCase):
    def test_installed_sleeve_has_one_segment_per_ring(self):
        from temsim.gun_accelerator_geometry import accelerator_outer_annuli
        from temsim.module_manifest import read_document
        from temsim.paths import INSTRUMENT_CONFIG_ROOT
        gun = read_document(INSTRUMENT_CONFIG_ROOT / "gun" / "FEG.toml")
        part = next(p for p in gun["parts"] if p["key"] == "feg_accelerator")
        segments = [a for a in accelerator_outer_annuli(part) if a.role == "divider_tube"]
        centres = part["stage_centers_z_mm"]
        self.assertEqual(len(segments), len(centres))
        self.assertEqual([s.divider_fraction for s in segments], [i / (len(centres) - 1) for i in range(len(centres))])
        for a, b, c0, c1 in zip(segments, segments[1:], centres, centres[1:]):
            self.assertAlmostEqual(b.start_mm - a.stop_mm, part["sleeve_segment_gap_mm"])
            self.assertAlmostEqual((a.stop_mm + b.start_mm) / 2, (c0 + c1) / 2)
        self.assertEqual((segments[0].start_mm, segments[-1].stop_mm),
                         (part["sleeve_start_local_z_mm"], part["sleeve_stop_local_z_mm"]))


class FemGunLensExcitationTest(unittest.TestCase):
    def test_setting_overrides_run_excitation_and_fem_default(self):
        from temsim.fem.profiles import fem_gun_lens_voltage_kv
        self.assertEqual(fem_gun_lens_voltage_kv({"gun_lens_voltage_kv": 1.2}, {"gun_lens_voltage_kv": 0.5}), 1.2)
        self.assertEqual(fem_gun_lens_voltage_kv(excitation={"gun_lens_voltage_kv": 0.5}), 0.5)
        self.assertGreaterEqual(fem_gun_lens_voltage_kv(), 0.0)
        with self.assertRaises(ValueError):
            fem_gun_lens_voltage_kv({"gun_lens_voltage_kv": -1.0})


class GunAxisCrossingTest(unittest.TestCase):
    def test_counts_real_crossings_and_ignores_grazing(self):
        from temsim.optics.relative_crossovers import axis_crossings
        z = np.linspace(0, 1, 101)
        once = np.stack([z - 0.3, np.zeros_like(z)], axis=-1)                       # crosses at z = 0.3
        twice = np.stack([(z - 0.3) * (z - 0.7), np.zeros_like(z)], axis=-1)        # crosses at 0.3 and 0.7
        graze = np.stack([1 + 0.001 * np.sin(40 * z) - 0.999 * np.exp(-((z - 0.5) / 0.05) ** 2),
                          np.zeros_like(z)], axis=-1)                               # approaches, never crosses
        counts = [len(c) for c in axis_crossings(np.stack([once, twice, graze]))]
        self.assertEqual(counts, [1, 2, 0])


if __name__ == "__main__":
    unittest.main()
