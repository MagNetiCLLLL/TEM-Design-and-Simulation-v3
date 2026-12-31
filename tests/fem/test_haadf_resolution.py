"""Distinguish absolute incident energy weights from detector counts and sampled peaks."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import elementary_charge

from temsim.fem import normal_default, si110_scattering
from temsim.fem.si110 import _mode_grids
from temsim.fem.tem_exit import silicon_110_unit
from tools.nanoprobe_total_field import si110_image
from tools.nanoprobe_total_field.haadf_resolution import _check_spectrum, _contrast_expectation, _nominal_columns


class HaadfResolutionTests(unittest.TestCase):
    def setUp(self):
        self.weights = np.array([1., 2., 1., 3.])*1.e-6
        self.energy = np.array([200000., 200001., 200000., 200003.])
        # The two lowest energies jointly carry 4 pA. Equal energies stay together.
        groups = [dict(mode_id=0, rays=3, energy_eV=200000.5, current_uA=4.e-6),
                  dict(mode_id=1, rays=1, energy_eV=200003., current_uA=3.e-6)]
        self.meta = dict(arrivals=4, sample_pA=7., modes=[dict(row) for row in groups],
                         wave=dict(modes=2, rays=4, sample_pA=7., mode_diagnostics=groups))

    def test_detector_and_pupil_must_match_each_group_even_at_equal_total_current(self):
        groups = _check_spectrum(self.weights, self.energy, self.meta)
        self.assertEqual([g["arrivals"] for g in groups], [3, 1])
        np.testing.assert_allclose([g["sample_pA"] for g in groups], [4., 3.])
        a, b = self.meta["modes"]
        a["current_uA"], b["current_uA"] = b["current_uA"], a["current_uA"]
        with self.assertRaisesRegex(ValueError, "Energy group"):
            _check_spectrum(self.weights, self.energy, self.meta)

    def test_pupil_energy_mismatch_fails_even_when_detector_rows_match(self):
        self.meta["wave"]["mode_diagnostics"][0]["energy_eV"] += .01
        with self.assertRaisesRegex(ValueError, "Energy group"):
            _check_spectrum(self.weights, self.energy, self.meta)

    def test_shifted_peak_cannot_substitute_for_nominal_column_with_zero_counts(self):
        x = np.linspace(-.136, .136, 17)
        line = [0]*17
        line[5], line[12] = 120, 100
        result = _nominal_columns(x, .136, line)
        left, right = result["sites"]
        self.assertIsNone(left["excess_in_shot_noise_units"])
        self.assertEqual(left["margin_over_larger_line_neighbor"], -120)
        self.assertEqual(right["excess_in_shot_noise_units"], 10.)
        self.assertAlmostEqual(right["position_pm"], 68.)
        with self.assertRaisesRegex(ValueError, "coordinates"):
            _nominal_columns(x+.01, .136, line)

    def test_expected_contrast_uses_absolute_doses_and_fixed_sites(self):
        axis = np.linspace(-.136, .136, 17)
        dose = elementary_charge*1.e9  # µA giving one electron per 1 ms dwell
        meta = dict(modes=[dict(current_uA=dose*n) for n in [10000, 20000]], dwell_us=1000.)
        p = np.zeros((17, 17))
        p[8, [4, 8, 12]] = [.2, .1, .3]
        q = np.zeros_like(p)
        q[8, [4, 8, 12, 13]] = [.4, .15, .25, .45]
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/"channels").mkdir()
            paths = [folder/"channels"/f"mode-{i}.npz" for i in (1, 2)]
            for path in paths:
                np.savez(path)
            self.assertIsNone(_contrast_expectation(folder, axis, meta))
            np.savez(paths[0], detected_probability=p)
            with self.assertRaisesRegex(ValueError, "Missing probabilities"):
                _contrast_expectation(folder, axis, meta)
            np.savez(paths[1], detected_probability=q)
            result = _contrast_expectation(folder, axis, meta)
            self.assertEqual(result, _contrast_expectation(folder, axis, meta))
            np.testing.assert_allclose(result["site_means_left_mid_right"], [10000., 4000., 8000.])
            self.assertAlmostEqual(result["midpoint_dip_relative_to_weaker_column"], .5)
            np.testing.assert_allclose(result["nominal_margin_above_eight_neighbors"], [10000., -1000.])
            self.assertFalse(result["nominal_columns_both_local_maxima"])
            low, high = result["single_scan_dip_interval_95"]
            self.assertTrue(.47 < low < .5 < high < .53)
            for path in paths:
                np.savez(path, detected_probability=np.zeros_like(p))
            result = _contrast_expectation(folder, axis, meta)
            self.assertEqual(result["defined_repeats"], 0)
            self.assertIsNone(result["single_scan_dip_interval_95"])


class HaadfMultisliceTests(unittest.TestCase):
    def test_only_dual_gap_uses_larger_default_and_pixels_wins(self):
        for geometry, args, pixels, backend in (
                (normal_default.DUAL_GAP, [], normal_default.DUAL_GAP_HAADF_PIXELS, "cpu-fp64"),
                (normal_default.DUAL_GAP, ["--pixels", "896", "--multislice", "cpu-fp32"], 896, "cpu-fp32"),
                ("installed", [], 512, "cpu-fp32")):
            trial = dict(illumination=dict(mode="nano_probe", geometry=geometry)), dict(axial_field_T=1.)
            with (self.subTest(geometry=geometry, args=args), TemporaryDirectory() as root,
                  patch.object(si110_image, "limit_worker"),
                  patch.object(si110_image, "validate_active_fem_profile"),
                  patch.object(si110_image, "trial_trace", return_value=trial),
                  patch.object(si110_image, "solve_projector", return_value=(SimpleNamespace(sample_bz_t=1.), {})),
                  patch.object(si110_image, "exit_modes", side_effect=RuntimeError("check grid")) as modes):
                with self.assertRaisesRegex(RuntimeError, "check grid"):
                    si110_image.main([str(Path(root)/"scan"), "--illumination", "beam", "--register-peak", *args])
                self.assertEqual(modes.call_args.kwargs["pixels"], pixels)
                self.assertEqual(modes.call_args.kwargs["multislice"], backend)

    def test_regulated_source_uses_the_wider_wave_cell(self):
        from temsim.physics.mg_emission import METHOD
        report = dict(illumination=dict(mode="nano_probe", geometry=normal_default.DUAL_GAP),
                      source_sampling=dict(method=METHOD))
        self.assertEqual(normal_default.haadf_pixels(report), 1152)
        self.assertEqual(normal_default.haadf_pixels(report, 1536), 1536)

    def test_preflight_checks_last_mode_before_scattering_first_mode(self):
        modes = [(None, {}, np.array([[dx, .0]]), None) for dx in (0., .69)]
        with self.assertRaisesRegex(ValueError, "specimen edge"):
            next(_mode_grids(modes, None, None, 17, 512, .004, .017))

    def test_cached_fp64_matches_native_abtem_for_every_ring_and_scan_site(self):
        n, pitch = 128, .0125
        q = np.fft.fftshift(np.fft.fftfreq(n, pitch))
        pupil = (np.hypot(q[:, None], q) < 7.)*np.exp(.1j*q)
        atoms, _ = silicon_110_unit(n*pitch*10.)
        axis = np.linspace(-.07, .07, 3)
        modes = [(pupil, dict(energy_eV=300_000., current_uA=.0003),
                  np.array([[.025, -.026], [-.019, .01]]), np.array([.4, .6]))]
        source = modes, atoms, atoms.cell[2, 2], axis, axis[2], .0003, {}

        def native(*args, xp, checks):
            yield from si110_scattering._exit_patterns(*args[:-1], scan_indices=args[-1], dtype=np.complex128)

        def run():
            mode, = si110_scattering.exit_modes({}, None, samples=3, bins=1,
                                                  pixels=n, pitch_nm=pitch, multislice="cpu-fp64")
            return mode

        with patch.object(si110_scattering, "_scan_source", return_value=source):
            _, angles, result, info = run()
            with patch("temsim.fem.si110_fp64.fp64_patterns", native):
                _, reference_angles, reference, _ = run()
        np.testing.assert_array_equal(angles, reference_angles)
        np.testing.assert_allclose(result, reference, rtol=1.e-11, atol=1.e-15)
        check, = info["wave"]["multislice"]["cpu_checks"]
        self.assertLess(max(check["l1_errors"]), 1.e-10)
