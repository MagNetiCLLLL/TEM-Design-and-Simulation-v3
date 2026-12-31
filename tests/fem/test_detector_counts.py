"""Si [110] shot sampling, translations and independent HAADF event recounts."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.constants import elementary_charge

from temsim.fem.detector_counts import audit_channels, load_scan, sample_electrons, scan_detector, tally
from temsim.fem.si110_scattering import radius_groups, translation_matrix


class DetectorCountTests(unittest.TestCase):
    def test_poisson_source_includes_unresolved_probability_without_rescaling(self):
        p = np.array([[[.5, .25], [0., 1.]]])
        current, dwell = 2.e-7, 1000.
        mean = current*dwell*1.e-12/elementary_charge
        events, missing = sample_electrons(p, current, dwell, np.random.default_rng(7))
        rng = np.random.default_rng(7)
        np.testing.assert_array_equal(events, rng.poisson(mean*p))
        np.testing.assert_array_equal(missing, rng.poisson(mean*np.array([[.25, 0.]])))
        for invalid in (p*1.1, -p, p*np.nan):
            with self.assertRaises(ValueError):
                sample_electrons(invalid, current, dwell, rng)

    def test_tally_counts_only_integer_hits_and_separates_all_loss_categories(self):
        events = np.array([[[13, 5, 7, 3], [23, 2, 0, 1]]], dtype=np.uint16)
        unresolved = np.array([[11, 4]])
        outcome = SimpleNamespace(hit=np.array([False, True, False, True]),
                                  stop_index=np.array([-1, -1, 2, -1]))
        counted = tally(events, unresolved, outcome)
        expected = dict(incident=[[39, 30]], unresolved=[[11, 4]], blocked=[[7, 0]],
                        missed=[[13, 23]], detected=[[8, 3]])
        for key, value in expected.items():
            np.testing.assert_array_equal(counted[key], value)
        for invalid in (events.astype(float), -events.astype(int), events[0], events[..., :-1],
                        np.full(events.shape, 2**62, np.int64)):
            with self.assertRaises(ValueError):
                tally(invalid, unresolved, outcome)
        outcome.hit[2] = True
        with self.assertRaises(ValueError):
            tally(events, unresolved, outcome)

    def test_bilinear_translations_preserve_flux_and_direction_without_wrap(self):
        raster = np.arange(49).reshape(7, 7)/50.
        mix = translation_matrix(3, 2, [[.005, 0.], [0., -.01]], [.75, .25], .01)
        expected = .375*(raster[2:5, 2:5]+raster[2:5, 3:6]) + .25*raster[1:4, 2:5]
        np.testing.assert_allclose((mix @ raster.ravel()).reshape(3, 3), expected)
        np.testing.assert_allclose(mix @ np.ones(49), 1.)
        self.assertTrue(np.all(mix.data >= 0.))
        for offset, weights in [([[.03, 0.]], [1.]), ([[0., 0.]], [.9]), ([[0., 0.]], [-1.])]:
            with self.assertRaises(ValueError):
                translation_matrix(3, 2, offset, weights, .01)

    def test_fft_bins_group_by_exact_squared_radius(self):
        squared, labels = radius_groups(4)
        np.testing.assert_array_equal(squared, [0, 1, 2, 4, 5, 8])
        np.testing.assert_array_equal(np.bincount(labels), [1, 4, 4, 2, 4, 1])
        self.assertEqual(labels.reshape(4, 4)[2, 2], 0)


class EventArchiveTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        stop = dict(key="liner", start_mm=0., end_mm=10., radius_mm=12.)
        geometry = dict(detector="haadf", active_shape="annulus", sample_z_mm=0., detector_z_mm=10.,
                        inner_mm=2., outer_mm=11., stops=[stop])
        projection = dict(geometry=geometry, incident_sha256="field", calibration=dict(mode="diffraction"),
                          validation=dict(status="PASS"))
        tracer = SimpleNamespace(geometry=SimpleNamespace(detector="haadf", stops=((0., 10., 12., "liner"),)),
                                 trace=self.trace)
        axis = np.linspace(-.14, .14, 5)
        self.theta = np.array([0., 10., 20., 30., 40.])
        probability = np.broadcast_to([.1, .25, .2, .15, .05], (5, 5, 5))
        modes = []
        for energy, current in ((200000., 1.e-7), (300000., 2.e-7)):
            info = dict(energy_eV=energy, current_uA=current, cutoff_mrad=45., sample_pA=.3,
                        transmitted_fraction_range=[.75, .75], abtem="test", thickness_nm=1.,
                        pitch_nm=.004, pixels=512, wave={})
            modes.append((axis, self.theta, probability, info))
        axis, self.arrays, self.meta = scan_detector(
            tracer, projection, modes, event_folder=self.folder/"channels")
        self.meta.update(field_sha256="field")
        self.axis = axis
        self.write_scan()
        self.path = self.folder/"channels"/"mode-1.npz"

    def trace(self, states, energy, *, canonical, keep):
        self.assertTrue(canonical)
        self.assertEqual(keep, 0)
        np.testing.assert_allclose(states[:, 2], self.theta*.001)
        np.testing.assert_array_equal(states[:, [0, 1, 3]], 0.)
        # Include both boundaries, a hole, an energy-dependent ring and a blocked channel.
        radius = np.array([0., 2., 3.5 if energy < 250000. else 1.9, 11., np.nan])
        return SimpleNamespace(hit=np.array([False, True, energy < 250000., True, False]),
                               stop_index=np.array([-1, -1, -1, -1, 0]),
                               stop_z_mm=np.array([10., 10., 10., 10., 7.]),
                               final_mm=np.column_stack((radius, np.zeros(5))))

    def write_scan(self):
        text = json.dumps(self.meta, allow_nan=False)
        np.savez(self.folder/"si110.npz", x_nm=self.axis, y_nm=self.axis, **self.arrays, metadata_json=text)
        (self.folder/"si110.json").write_text(text, encoding="utf-8")

    def test_detector_only_records_transport_and_counts(self):
        for key in ("doublet_evidence", "nominal_columns_both_local_maxima",
                    "midpoint_dip_relative_to_weaker_column", "beam", "column_separation_nm"):
            self.assertNotIn(key, self.meta)
        self.assertEqual(audit_channels(self.folder)["counts"], self.meta["counts"])

    def test_independent_recount_of_mixed_energy_archive(self):
        with patch("temsim.fem.detector_counts.tally", side_effect=AssertionError):
            report = audit_channels(self.folder)
        self.assertEqual(report["status"], "PASS")
        self.assertEqual(report["modes"], 2)
        self.assertEqual(report["pixels"], 25)
        self.assertEqual(report["counts"], self.meta["counts"])
        expected = np.zeros((5, 5), dtype=np.int64)
        for i, rings in [(1, [1, 2, 3]), (2, [1, 3])]:
            with np.load(self.path.with_name(f"mode-{i}.npz")) as raw:
                expected += raw["electrons"][..., rings].sum(axis=2)
        np.testing.assert_array_equal(self.arrays["detected"], expected)
        self.assertAlmostEqual(report["detected_pA"], expected.sum()*elementary_charge*1.e18/25000.)

    def test_annular_probability_does_not_rescale_missing_or_blocked_flux(self):
        self.assertEqual(audit_channels(self.folder)["status"], "PASS")
        for mode, accepted in [(1, .60), (2, .40)]:
            with np.load(self.path.with_name(f"mode-{mode}.npz")) as data:
                np.testing.assert_allclose(data["site_probability"].sum(axis=1), [.75]*3)
                np.testing.assert_allclose(data["detected_probability"], np.full((5, 5), accepted))

    def test_expected_site_flux_checked_by_independent_detector_acceptance(self):
        self.meta["modes"][0].pop("channel_sha256")
        self.write_scan()
        with np.load(self.path) as archive:
            raw = dict(archive)
        hit = raw["detected_probability"].copy()
        hit[2, 1] = .40
        for key, invalid in (("detected_probability", hit), ("site_probability", raw["site_probability"]*2),
                             ("site_probability", -raw["site_probability"])):
            np.savez(self.path, **(raw | {key:invalid}))
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "probabilities"):
                audit_channels(self.folder)
        raw.pop("detected_probability")
        np.savez(self.path, **raw)
        with self.assertRaisesRegex(ValueError, "probabilities"):
            audit_channels(self.folder)
        raw.pop("site_probability")
        np.savez(self.path, **raw)
        self.assertEqual(audit_channels(self.folder)["status"], "PASS")

    def test_reject_pixel_swap_even_when_every_global_total_and_dwell_balance_is_preserved(self):
        # Emulate early archives without file digests. Swap one hit with one
        # miss between two pixels, preserving all mode and channel totals.
        for record in self.meta["modes"]:
            record.pop("channel_sha256")
        self.write_scan()
        self.assertEqual(audit_channels(self.folder)["status"], "PASS")
        with np.load(self.path) as archive:
            raw = dict(archive)
        raw["electrons"][0, :2, :2] += [[1, -1], [-1, 1]]
        np.savez(self.path, **raw)
        with self.assertRaisesRegex(ValueError, "image"):
            audit_channels(self.folder)

    def test_reject_invalid_radii_hits_stop_owners_energies_and_event_cubes(self):
        self.meta["modes"][0].pop("channel_sha256")
        self.write_scan()
        with np.load(self.path) as archive:
            raw = dict(archive)
        for key, value in [
            ("radius_mm", [0., 1.99, 3.5, 11., np.nan]), ("radius_mm", [0., 2., 3.5, 11., 7.]),
            ("hit", ~raw["hit"]), ("stop_index", [-1, -1, -1, -1, 1]),
            ("stop_z_mm", [10., 10., 10., 10., -1.]), ("stop_z_mm", [9., 10., 10., 10., 7.]),
            ("canonical_mrad", self.theta[::-1]), ("energy_eV", 300000.),
            ("electrons", raw["electrons"].astype(float)), ("electrons", raw["electrons"][:, :-1]),
            ("unresolved", -raw["unresolved"]),
        ]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                np.savez(self.path, **(raw | {key:value}))
                audit_channels(self.folder)

    def test_reject_stale_digests_missing_files_and_false_stop_receipts(self):
        with np.load(self.path) as archive:
            raw = dict(archive)
        raw["radius_mm"][2] += .01  # Still inside the annulus.
        np.savez(self.path, **raw)
        with self.assertRaisesRegex(ValueError, "digest"):
            audit_channels(self.folder)
        self.meta["modes"][0].pop("channel_sha256")
        self.meta["modes"][0]["stopped_by"][0]["electrons"] += 1
        self.write_scan()
        with self.assertRaisesRegex(ValueError, "stop totals"):
            audit_channels(self.folder)
        self.path.unlink()
        with self.assertRaisesRegex(ValueError, "Missing"):
            audit_channels(self.folder)

    def test_reject_false_current_and_unbalanced_pixel(self):
        self.meta["detected_pA"] *= 2.
        self.write_scan()
        with self.assertRaisesRegex(ValueError, "currents"):
            audit_channels(self.folder)
        self.arrays["incident"][1, 0] += 1
        self.write_scan()
        with self.assertRaisesRegex(ValueError, "balance"):
            load_scan(self.folder/"si110.npz")

    def test_reject_mismatched_report_detector_and_incomplete_bore(self):
        (self.folder/"si110.json").write_text("{}", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "metadata"):
            audit_channels(self.folder)
        projection = self.meta["projection"]
        projection["calibration"]["detector"] = "camera"
        self.write_scan()
        with self.assertRaisesRegex(ValueError, "geometry"):
            audit_channels(self.folder)
        projection["calibration"]["detector"] = "haadf"
        projection["geometry"]["stops"][0]["end_mm"] = 9.
        self.write_scan()
        with self.assertRaisesRegex(ValueError, "bore"):
            audit_channels(self.folder)
