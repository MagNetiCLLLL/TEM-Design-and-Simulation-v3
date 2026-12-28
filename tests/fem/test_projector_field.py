"""Physical winding, support and specimen-handoff checks for the projector."""
from copy import deepcopy
import json
import unittest
from unittest.mock import patch

import numpy as np
from scipy.integrate import trapezoid
from scipy.interpolate import CubicSpline

from temsim.fem.lens_scan_fields import load_bore_table
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector_field import _extract, _match_strength, _symmetric_objective, projector_field
from temsim.fem.projector_profiles import installed_lens_profiles, principal_lobe


class ProjectorFieldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())
        cls.field = projector_field(cls.profile, 2986.65)

    def test_series_and_independent_current_basis(self):
        f = self.field
        self.assertEqual(f.names, ("OL", "DL", "IL", "P1", "P2"))
        self.assertEqual(f.z_mm[0], self.profile["specimen_upper_surface_z_mm"])
        self.assertEqual(f.z_mm[-1], 2986.65)
        self.assertLessEqual(np.diff(f.z_mm).max(), .05+1.e-10)
        self.assertEqual(f.bz_t_per_a.shape, (len(f.z_mm), len(f.names)))
        self.assertLess(max(f.meta["mesh"]["relative_residuals"]), 1.e-7)
        self.assertEqual([p["turns"] for p in f.meta["packs_mm"]["OL"]], [580, 580])
        names = ("objective_lens", "diffraction_lens", "intermediate_lens",
                 "projector_lens_1", "projector_lens_2")
        for i, lens in enumerate(names):
            currents = {v for key, v in self.profile["current_A"].items() if key.split("/")[0] == lens}
            self.assertEqual(currents, {f.currents_a[i]})
            lower, upper = f.meta["windows_mm"][f.names[i]]
            outside = (f.z_mm < lower) | (f.z_mm > upper)
            self.assertFalse(np.any(f.bz_t_per_a_r[outside, :, i]))
            self.assertGreater(f.bz_t_per_a[:, i].max(), 0.)
        changed = f.currents_a.copy()
        changed[1] += .5
        np.testing.assert_allclose(f.bz_t_per_a @ changed - f.bz_t_per_a @ f.currents_a,
                                   f.bz_t_per_a[:, 1]*.5, atol=1.e-14)
        self.assertAlmostEqual(f.meta["peak_z_mm"]["DL"], 1864.7, delta=1.)
        self.assertAlmostEqual(f.meta["peak_z_mm"]["P2"], 2376.9, delta=1.)
        json.dumps(f.meta, allow_nan=False)

    def test_radial_continuation_and_native_handoff(self):
        f = self.field
        np.testing.assert_array_equal(f.radii_mm, np.arange(41)*.25)
        np.testing.assert_array_equal(f.bz_t_per_a, f.bz_t_per_a_r[:, 0, :])
        self.assertTrue(np.isfinite(f.bz_t_per_a_r).all())
        self.assertLess(f.meta["ol_overlap_max_difference_T"], .001)
        profile = load_bore_table(self.profile, "column")
        native = CubicSpline(profile["z_m"]*1000., profile["polar_field_T"][:, :, 0, 2])
        r = profile["radii_m"]*1000.
        centre = f.meta["ol_centre_mm"]
        for j in (0, 8, 100):
            z = f.z_mm[j] if j < 10 else 2*centre - f.z_mm[j]
            expected = CubicSpline(r**2, native(z))(f.radii_mm[:12]**2)
            actual = f.bz_t_per_a_r[j, :12] @ f.currents_a
            np.testing.assert_allclose(actual, expected, atol=1.e-10)
        # Distinguish an on-axis-only field copied into the entire bore.
        for i in range(1, len(f.names)):
            peak = f.bz_t_per_a[:,i].argmax()
            self.assertGreater(abs(f.bz_t_per_a_r[peak, -1, i]-f.bz_t_per_a[peak, i]), 1.e-5)

    def test_coarser_mesh_preserves_integrated_strength(self):
        coarse = projector_field(self.profile, 2986.65, pitch_mm=.75)
        def strength(f):
            return np.sum((f.bz_t_per_a[:-1]**2 + f.bz_t_per_a[1:]**2)*np.diff(f.z_mm)[:, None]/2, axis=0)
        np.testing.assert_allclose(strength(self.field), strength(coarse), rtol=.005)
        self.assertNotEqual(self.field.meta["basis_sha256"], coarse.meta["basis_sha256"])

    def test_compact_shape_matches_each_strength_and_keeps_objective(self):
        base = self.field
        with patch("temsim.fem.projector_nonlinear.circuit", side_effect=AssertionError):
            trial = projector_field(self.profile, base.z_mm[-1], compact=True)
        self.assertEqual(trial.meta["shape_normalization"], "isolated_bz2_integral")
        with self.assertRaisesRegex(ValueError, "installed linear"):
            installed_lens_profiles(self.profile, trial, dict(zip(trial.names, trial.currents_a)))
        self.assertEqual(trial.meta["linear_relative_permeability"], base.meta["linear_relative_permeability"])
        self.assertEqual(trial.meta["installed_section_sha256"], base.meta["section_sha256"])
        np.testing.assert_array_equal(trial.bz_t_per_a_r[:, :, 0], base.bz_t_per_a_r[:, :, 0])
        np.testing.assert_array_equal(trial.bz_t_per_a_r[:, 0], trial.bz_t_per_a)
        np.testing.assert_allclose(trapezoid(trial.bz_t_per_a**2, trial.z_mm, axis=0),
                                   trapezoid(base.bz_t_per_a**2, base.z_mm, axis=0), rtol=2.e-13)
        for i, name in enumerate(trial.names[1:], 1):
            self.assertFalse(np.allclose(base.bz_t_per_a[:, i], trial.bz_t_per_a[:, i]))
            self.assertEqual(trial.meta["packs_mm"][name][0]["turns"], 480)
            lo, hi = trial.meta["windows_mm"][name]
            self.assertFalse(np.any(trial.bz_t_per_a_r[(trial.z_mm < lo) | (trial.z_mm > hi), :, i]))
        # A signed drive far above the B-H range must scale the entire bore, without clipping.
        drives = np.array([0., 16., -32., 8., -12.])
        strong = trial.bz_t_per_a_r @ (-100.*drives)
        self.assertGreater(abs(strong[:, 0]).max(), 10.)
        np.testing.assert_allclose(strong, -100.*(trial.bz_t_per_a_r @ drives), atol=1.e-12)
        self.assertEqual(self.profile, load_profile(default_fem_profile()))

    def test_installed_poles_match_their_own_windings_and_full_grid_widths(self):
        f = self.field
        currents = dict(OL=-11.714, DL=-1., IL=5., P1=3., P2=2.)
        rows = installed_lens_profiles(self.profile, f, currents)
        expected = {"DL": (23.5, 33., 20., 360, 90., 38.44), "IL": (6., 10.75, 10.75, 648, 162., 14.87),
                    "P1": (40., 20., 20., 432, 108., 48.05), "P2": (7., 10.75, 10.75, 648, 162., 15.23)}
        for name, values in expected.items():
            p = rows[name]
            np.testing.assert_allclose([p[k] for k in ("gap_mm", "upper_radius_mm", "lower_radius_mm",
                                       "turns", "coil_length_mm")], values[:-1])
            self.assertAlmostEqual(p["fwhm_mm"], values[-1], delta=.025)
            full = f.bz_t_per_a[:, f.names.index(name)] * currents[name]
            peak, _, _, width = principal_lobe(f.z_mm, full)
            self.assertAlmostEqual(width, p["fwhm_mm"], places=8)
            self.assertEqual(full[peak], p["peak_t"])
            self.assertAlmostEqual(width, principal_lobe(np.array(p["z_mm"]), p["bz_t"])[-1], places=8)
        self.assertLess(rows["DL"]["peak_t"], 0.)
        with self.assertRaisesRegex(ValueError, "bracket"):
            principal_lobe(np.arange(3), np.ones(3))

    def test_uniform_bore_scaling_and_invalid_basis(self):
        z = np.linspace(0., 1., 31)
        reference = np.column_stack([z]*5)
        unit = reference * np.array([1., 2., 3., 4., 5.])
        bore = unit[:, None, :]*np.array([1., .75, .5])[None, :, None]
        gain = _match_strength(z, reference, unit, bore)["coil_a_per_input_a"]
        self.assertAlmostEqual(gain["P2"], .2)
        np.testing.assert_allclose(bore[:, 2], .5*reference)
        np.testing.assert_allclose(unit, reference)
        unit[:, 1] = 0.
        with self.assertRaisesRegex(ValueError, "nonzero"):
            _match_strength(z, reference, unit, bore)

    def test_image_column_moves_all_projector_sections_but_not_the_ol(self):
        from temsim.fem import image_column
        from temsim.fem.post_objective import CURRENT_A
        geometry = image_column.geometry(self.profile, "camera")
        shifted = image_column.extend(self.field, geometry, CURRENT_A)
        currents = dict.fromkeys(self.field.names, 1.)
        old = installed_lens_profiles(self.profile, self.field, currents)
        new = installed_lens_profiles(self.profile, shifted, currents)
        self.assertEqual(shifted.meta["windows_mm"]["OL"], self.field.meta["windows_mm"]["OL"])
        for name in old:
            for key in ("gap_center_mm", "coil_start_mm", "coil_stop_mm"):
                self.assertAlmostEqual(new[name][key]-old[name][key], image_column.SHIFT)
            for key in ("upper_zr_mm", "lower_zr_mm"):
                np.testing.assert_allclose(new[name][key], np.asarray(old[name][key])+[image_column.SHIFT, 0.])
        shifted.meta["projection_shift_mm"] += .1
        with self.assertRaisesRegex(ValueError, "geometry"):
            installed_lens_profiles(self.profile, shifted, currents)

    def test_open_detector_and_asymmetric_objectives_are_rejected(self):
        for detector in (float("nan"), 1500., 2380.):
            with self.assertRaises(ValueError):
                projector_field(self.profile, detector)
        p = deepcopy(self.profile)
        p["current_A"]["objective_lens/physical-pack-4"] += .1
        with self.assertRaisesRegex(ValueError, "currents"):
            projector_field(p, 2986.65)
        origin, _, _, _, spec = _extract(self.profile)
        centre = self.field.meta["ol_centre_mm"] - origin
        broken = json.loads(spec)
        broken["packs"]["OL"][0]["turns"] += 1
        with self.assertRaisesRegex(ValueError, "packs"):
            _symmetric_objective(broken, centre)
        broken = json.loads(spec)
        broken["iron"]["objective_upper_pole/body"]["zr_mm"][0][0] += .1
        with self.assertRaisesRegex(ValueError, "iron"):
            _symmetric_objective(broken, centre)
