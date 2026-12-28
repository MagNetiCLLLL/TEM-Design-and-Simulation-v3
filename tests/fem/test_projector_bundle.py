"""Reference and illumination bundles through the calibrated FEM projector CLI."""

from contextlib import redirect_stderr, redirect_stdout
import hashlib
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.profiles import default_c1_fem_profile, default_fem_profile, input_file, load_profile
from temsim.fem.ray_paths import representative_indices
from temsim.fem.relay import reference
from tools.nanoprobe_total_field import illumination, plot_projector, projector_trace


class ProjectorBundleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.output = self.root / "projection"
        self.profile = load_profile(default_fem_profile())
        # The test runner must retain its CPU affinity for subsequent suites.
        self.limit = self.enterContext(patch.object(projector_trace, "limit_worker"))
        self.run_normal = self.enterContext(patch.object(illumination, "run_dual_gap",
                                                        side_effect=AssertionError("Unexpected illumination run")))
        self.enterContext(redirect_stdout(StringIO()))

    def project(self, *options):
        projector_trace.main([str(self.output), *options])
        self.limit.assert_called_once_with()
        report = load_profile(self.output / "projection.json")
        path = self.output / "paths.npz"
        self.assertEqual(report["path_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(report["validation"]["status"], "PASS")
        with np.load(path, allow_pickle=False) as data:
            arrays = dict(data)
        n = len(arrays["source_ids"])
        for key in ("hit", "stop_index"):
            np.testing.assert_array_equal(arrays[key], arrays["all_" + key][:n])
        np.testing.assert_array_equal(arrays["source_ids"], arrays["all_ids"][:n])
        np.testing.assert_allclose(arrays["xy_mm"][:, -1], arrays["final_mm"][:n], equal_nan=True)
        return report, arrays

    def test_default_camera_continues_weighted_normal_beam(self):
        self.run_normal.side_effect = self.fresh_trial
        report, paths = self.project()
        directory = self.root / "projection-illumination"
        self.run_normal.assert_called_once_with(directory, default_fem_profile())
        source = load_profile(directory / "result.json")
        self.assertEqual(report["incident_sha256"], source["field_sha256"])
        self.assertEqual(report["incident_landings_sha256"], source["landings_sha256"])
        self.assertEqual(report["specimen_rays"], source["sample"])
        self.assertEqual(report["energy_source"], "Individual specimen arrival energies")
        with np.load(directory / "landings.npz", allow_pickle=False) as data:
            ids = data["ray_ids"]
            weights = data["current_uA"]
            xy_mm = data["end"][:, :2] * 1000
        order = np.argsort(paths["all_ids"])
        np.testing.assert_array_equal(paths["all_ids"][order], np.sort(ids))
        np.testing.assert_array_equal(paths["current_uA"][order], weights[np.argsort(ids)])
        by_id = dict(zip(ids, xy_mm))
        np.testing.assert_allclose(paths["xy_mm"][:, 0], [by_id[k] for k in paths["source_ids"]])
        self.assertAlmostEqual(report["sample_pA"], weights.sum() * 1.e6)
        self.assertAlmostEqual(report["detector_pA"], paths["current_uA"][paths["all_hit"]].sum() * 1.e6)
        self.assertAlmostEqual(sum(report[k+"_pA"] for k in ("detector", "blocked", "missed", "turned")),
                               report["sample_pA"])

    def test_screen_uses_its_own_calibrated_front_surface(self):
        self.run_normal.side_effect = self.fresh_trial
        report, paths = self.project("--detector", "flu_screen", "--target", "50")
        self.assertEqual(report["calibration"]["detector"], "flu_screen")
        self.assertEqual(report["geometry"]["retracted_upstream"], ["haadf"])
        self.assertAlmostEqual(paths["z_mm"][-1], 2714.15)
        self.assertAlmostEqual(report["validation"]["b_norm_mm"], 50., delta=.05)
        self.assertGreater(report["detector_rays"], 0)
        self.assertAlmostEqual(report["detector_pA"], paths["current_uA"][paths["all_hit"]].sum()*1.e6)

    def test_plot_uses_the_same_default_and_respects_custom_profiles(self):
        for options, expected in ((["--reference"], None),
                                  (["--profile", str(default_c1_fem_profile())], None),
                                  (["--illumination", str(self.root)], self.root)):
            with self.subTest(options=options), patch.object(plot_projector, "_incident",
                                                            side_effect=RuntimeError("stop before plot")) as read:
                with self.assertRaisesRegex(RuntimeError, "stop before plot"):
                    plot_projector.main([str(self.root), str(self.output), *options])
                self.assertEqual(read.call_args.args[1], expected)
        self.run_normal.assert_not_called()

    def test_tip_to_camera_concatenation_matches_ids_after_reordering(self):
        from temsim.fem.ray_paths import FEMRayPaths
        xy = np.zeros((3, 3, 2))
        xy[:, 1, 0] = [1., 3., 5.]
        rays = FEMRayPaths(np.array([0., 450., 1600.]), xy, np.array([42, 17, 8]), np.array([3, 2, 3]))
        projected = dict(source_ids=[8, 42], hit=np.array([True, True]), z_mm=np.array([1600., 2986.65]),
                         xy_mm=np.array([[[0., 0.], [7., 0.]], [[0., 0.], [9., 0.]]]))
        z, x = plot_projector._tip_to_camera(rays, projected)
        np.testing.assert_array_equal(z, [0., 450., 1600., 2986.65])
        np.testing.assert_array_equal(x, [[0., 5., 0., 7.], [0., 1., 0., 9.]])

    def test_custom_profile_keeps_its_own_beam(self):
        manifest = default_c1_fem_profile()
        with patch.object(projector_trace, "project_bundle", side_effect=RuntimeError("stop before trace")) as project:
            with self.assertRaisesRegex(RuntimeError, "stop before trace"):
                projector_trace.main([str(self.output), "--profile", str(manifest)])
        self.assertIsNone(project.call_args.args[1])
        self.run_normal.assert_not_called()

    def test_default_never_reuses_a_partial_output_or_falls_back_to_an_archive(self):
        folder = self.root / "projection-illumination"
        folder.mkdir()
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            projector_trace.main([str(self.output)])
        with self.assertRaisesRegex(ValueError, "--illumination"), patch.object(plot_projector, "_incident") as read:
            plot_projector.draw(self.root, self.output)
        read.assert_not_called()
        self.run_normal.assert_not_called()
        self.assertFalse(self.output.exists())

    def test_plot_matches_both_projections_to_local_arrivals(self):
        self.run_normal.side_effect = self.fresh_trial
        for mode in ("imaging", "diffraction"):
            projector_trace.main([str(self.root / (mode + "-camera")), "--mode", mode])
        self.assertEqual(self.run_normal.call_count, 2)
        image = self.root / "rays.png"
        with patch.object(plot_projector, "_rays", wraps=plot_projector._rays) as plotted:
            plot_projector.draw(self.root, image)
        self.assertEqual(plotted.call_count, 3)
        for call in plotted.call_args_list[1:]:
            z = call.args[1]
            self.assertAlmostEqual(z[0], 0.)
            self.assertAlmostEqual(z[-1], 2986.65)
            self.assertEqual(np.count_nonzero(z == self.profile["specimen_upper_surface_z_mm"]), 1)
        self.assertGreater(image.stat().st_size, 0)
        # A different energy spread leaves the field, IDs, weights and displayed handoff unchanged.
        self.trial(self.root / "imaging-camera-illumination", energy_offset=10.)
        with self.assertRaisesRegex(ValueError, "specimen arrivals"):
            plot_projector.draw(self.root, self.output)
        self.assertFalse(self.output.exists())
        self.assertEqual(self.run_normal.call_count, 2)

    def test_reference_and_explicit_arrivals_are_mutually_exclusive(self):
        for worker, args in ((projector_trace, ["--incident"]), (plot_projector, ["plot.png", "--illumination"])):
            with self.subTest(worker=worker.__name__), self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                worker.main([str(self.output), *args, str(self.root), "--reference"])
        self.limit.assert_not_called()

    def test_reference_camera_continues_archived_arrivals_by_id(self):
        report, paths = self.project("--reference")
        self.assertEqual(report["turned"], 0)
        self.assertEqual(report["turn_checks"], [])
        self.assertEqual(set(report["lens_profiles"]), {"DL", "IL", "P1", "P2"})
        self.assertAlmostEqual(sum(report[k+"_pA"] for k in ("detector", "blocked", "missed", "turned")),
                               report["sample_pA"])
        self.assertEqual(report["geometry"]["detector"], "camera")
        self.assertEqual(report["calibration"]["mode"], "diffraction")
        self.assertAlmostEqual(report["validation"]["b_norm_mm"], 50., delta=.05)
        with np.load(input_file(self.profile, "specimen_data"), allow_pickle=False) as data:
            ids = data["source_ids"]
            xy_mm = data["xy_um"] * .001
            pA = data["current_nA"].sum() * 1000
        np.testing.assert_array_equal(np.sort(paths["all_ids"]), np.sort(ids))
        by_id = dict(zip(ids, xy_mm))
        np.testing.assert_allclose(paths["xy_mm"][:, 0], [by_id[k] for k in paths["source_ids"]])
        self.assertTrue(paths["all_hit"].all())
        self.assertEqual(report["detector_rays"], len(ids))
        self.assertAlmostEqual(report["detector_pA"], pA)

    def fresh_trial(self, directory, manifest):
        self.assertEqual(manifest, default_fem_profile())
        self.trial(directory)
        return load_profile(directory / "result.json")

    def trial(self, directory=None, *, energy_offset=0.):
        directory = directory or self.root
        directory.mkdir(exist_ok=True)
        # More arrivals than display paths. Per triplet, the central beam misses
        # through the HAADF hole, the second ray hits, and the third clips.
        ids = 201 + 2 * np.arange(66)
        current = np.arange(1, len(ids)+1)**2 * 1.e-9
        end = np.zeros((len(ids), 4))
        end[:, 2] = np.tile([0., .05, .15], len(ids)//3)
        path = directory / "landings.npz"
        np.savez_compressed(path, end=end, energy_eV=np.linspace(300000., 300001., len(ids)) + energy_offset,
                            ray_ids=ids, current_uA=current)
        selected = representative_indices(np.arange(len(ids)), 64)
        np.savez_compressed(directory / "paths.npz", field_sha="trial", source_ids=ids[selected],
                            groups=np.full(len(selected), 3), xy_mm=np.zeros((len(selected), 2, 2)),
                            z_mm=[0., self.profile["specimen_upper_surface_z_mm"]])
        plan = dict(reference=reference(self.profile), field_sha256="trial",
                    current_A=self.profile["current_A"], geometry="installed",
                    mode="nano_probe", foil_diameter_um=60.)
        result = dict(sample=len(ids), sample_nA=current.sum()*1000., field_sha256="trial",
                      illumination=plan, landings_sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        (directory / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return ids, current

    def test_trial_haadf_scores_all_rays_with_their_own_currents(self):
        ids, current = self.trial()
        report, paths = self.project("--incident", str(self.root), "--profile", str(default_fem_profile()),
                                     "--detector", "haadf", "--target", "50",
                                     "--objective-um", "200", "--selected-area-um", "1000")
        self.assertEqual(len(paths["source_ids"]), 64)
        self.assertEqual(report["specimen_rays"], len(ids))
        self.assertEqual((report["detector_rays"], report["missed"], report["blocked"]), (22, 22, 22))
        np.testing.assert_array_equal(np.sort(paths["all_ids"][paths["all_hit"]]), ids[1::3])
        np.testing.assert_allclose(paths["current_uA"][np.argsort(paths["all_ids"])], current)
        stops = report["geometry"]["stops"]
        blocked = paths["all_stop_index"] >= 0
        self.assertEqual({stops[i]["key"] for i in paths["all_stop_index"][blocked]}, {"objective_aperture"})
        self.assertAlmostEqual(report["detector_pA"], 1.e6 * current[1::3].sum())

    def test_reject_changed_trial_and_existing_destination(self):
        self.trial()
        (self.root / "landings.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "changed"):
            self.project("--incident", str(self.root))
        self.assertFalse(self.output.exists())
        with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
            projector_trace.main([str(self.root)])
        self.limit.assert_called_once_with()
