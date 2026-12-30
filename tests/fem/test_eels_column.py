"""Physical handoff, loss energy accounting and label-free identity checks."""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import numpy as np

from temsim.fem import eels_joint, eels_relay as relay, eels_silicon as si, eels_vacuum, normal_default
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.ray_paths import FEMRayPaths
from tools.nanoprobe_total_field import eels_joint as worker
from tools.nanoprobe_total_field.eels_column import _input_digest, _join, _sampling, run_column, validate


class EELSEmissionTests(TestCase):
    def test_double_launch_rebuilds_the_sobol_partition_at_fixed_current(self):
        profile = load_profile(default_fem_profile())
        self.assertEqual(normal_default.COUNT, 100_000)
        default, _ = normal_default.launch_records(profile)
        weights, parents = normal_default.launch_records(profile, emitted=200_000)
        self.assertEqual((len(default), len(weights), len(parents)), (100_000, 200_000, 200_000))
        self.assertAlmostEqual(weights.sum(), default.sum(), places=10)
        self.assertAlmostEqual(weights.sum(), profile["source_current_uA"], places=10)
        self.assertFalse(np.array_equal(default, weights[: len(default)]))
        nets = _sampling(200_000)["runs"]
        self.assertEqual([row["emitted"] for row in nets], [131072, 65536, 2048, 1024, 256, 64])
        self.assertEqual([row["seed"] for row in nets], list(range(1249, 1255)))
        weights, parents = normal_default.launch_records(profile, emitted=400_000)
        self.assertEqual((len(weights), len(parents)), (400_000, 400_000))
        self.assertAlmostEqual(weights.sum(), default.sum(), places=10)
        self.assertEqual([r["emitted"] for r in _sampling(400_000)["runs"]], [2*r["emitted"] for r in nets])
        self.assertEqual(_sampling(524_288)["runs"], [dict(emitted=524_288, seed=1249)])
        weights, parents = normal_default.launch_records(profile, emitted=524_288)
        self.assertEqual((len(weights), len(parents)), (524_288, 524_288))
        self.assertAlmostEqual(weights.sum(), default.sum(), places=10)
        for n in (0, 100_001, True, 200_000.0):
            with self.assertRaises(ValueError):
                _sampling(n)

    def test_request_and_receipt_must_use_the_same_emission_count(self):
        with TemporaryDirectory() as root:
            out = Path(root) / "measure"
            with (patch("tools.nanoprobe_total_field.illumination.run_dual_gap") as gun,
                  patch.object(normal_default, "verify", side_effect=ValueError("different count")) as verify,
                  patch.object(relay, "assembly") as build):
                for settings, count in (({}, 100_000), (dict(emitted=200_000), 200_000), (dict(emitted=400_000), 400_000)):
                    with self.assertRaisesRegex(ValueError, "different count"):
                        run_column(out, **settings)
                    self.assertEqual(gun.call_args.kwargs, dict(count=count, seed=normal_default.SEED))
                    self.assertEqual(verify.call_args.kwargs, dict(dual_gap=True, emitted=count, seed=normal_default.SEED))
                    self.assertEqual(gun.call_args.args[0], verify.call_args.args[0])
                    build.assert_not_called()
                gun.reset_mock()
                with self.assertRaisesRegex(ValueError, "different count"):
                    run_column(out, emitted=200_000, beam=Path(root) / "existing")
                gun.assert_not_called()

    def test_independent_seed_changes_source_draws_without_changing_current(self):
        profile = load_profile(default_fem_profile())
        self.assertEqual(_sampling(1_048_576, 39017)["runs"], [{"emitted": 1_048_576, "seed": 39017}])
        w1, p1 = normal_default.launch_records(profile, emitted=131_072, seed=69203)
        w2, p2 = normal_default.launch_records(profile, emitted=131_072, seed=39017)
        self.assertFalse(np.array_equal(p1, p2))
        np.testing.assert_array_equal(w1, w2)
        for seed in (-1, 2**31, True, 4.1):
            with self.assertRaises(ValueError):
                _sampling(131_072, seed)


class EELSVacuumTests(TestCase):
    def setUp(self):
        self.end = np.array([[2e-10, -1e-9, 0.024, -0.006], [2e-9, 1e-10, 0.011, 0.014]])
        self.energy = np.array([300000.3, 300000.65])
        states, events, specimen = eels_vacuum.pass_through(self.end, self.energy)
        self.column = dict(specimen=specimen, sample=2, passed_projector=1)
        self.packet = dict(
            specimen_out_mm=states * [1000, 1000, 1, 1],
            specimen_loss_ev=events["loss_ev"],
            specimen_incident_ev=self.energy,
            incident_ev=self.energy[1:],
            energy_ev=self.energy[1:].copy(),
            **{name: values[1:] for name, values in events.items()},
        )

    def test_empty_plane_preserves_angles_and_source_energy(self):
        states, events, specimen = eels_vacuum.pass_through(self.end, self.energy)
        self.assertFalse(np.shares_memory(self.end, states))
        np.testing.assert_array_equal(states, self.end)
        np.testing.assert_array_equal(self.energy - events["loss_ev"], self.energy)
        self.assertEqual(specimen["zero"], 2)
        self.assertIsNone(specimen["seed"])
        eels_vacuum.verify(self.column, self.packet)
        for energy in ([], [1], [np.nan, 1], [-1, 1]):
            with self.assertRaises(ValueError):
                eels_vacuum.pass_through(self.end, energy)

    def test_vacuum_record_rejects_scattering_even_on_a_stopped_ray(self):
        for name in ("specimen_loss_ev", "kick", "order", "ionisation", "plasmon", "loss_ev", "energy_ev"):
            changed = self.packet[name].copy()
            changed.flat[0] += 1
            with self.subTest(name=name), self.assertRaises(ValueError):
                eels_vacuum.verify(self.column, {**self.packet, name: changed})
        with self.assertRaises(ValueError):
            eels_vacuum.verify({**self.column, "specimen": dict(self.column["specimen"], thickness_nm=1)}, self.packet)

    def test_mono_vacuum_is_an_energy_assignment_without_an_energy_filter(self):
        ref = 300000.551
        states, events, spec = eels_vacuum.pass_through(self.end, self.energy, mono_ev=ref)
        np.testing.assert_array_equal(states, self.end)
        np.testing.assert_array_equal(events["loss_ev"], [0.0, 0.0])
        self.assertEqual(spec["source_mean_ev"], self.energy.mean())
        col = dict(self.column, reference_ev=ref, specimen=spec)
        self.assertEqual(eels_joint._schema(col), eels_joint.MONO_SCHEMA)
        data = dict(self.packet, pre_calibration_ev=self.energy, specimen_incident_ev=np.full(2, ref),
                    incident_ev=np.array([ref]), energy_ev=np.array([ref]))
        eels_vacuum.verify(col, data)
        for changed in (dict(specimen_incident_ev=self.energy), dict(pre_calibration_ev=np.zeros(2)),
                        dict(energy_ev=np.array([ref + 0.1]))):
            with self.assertRaises(ValueError):
                eels_vacuum.verify(col, dict(data, **changed))
        with self.assertRaises(ValueError):
            eels_vacuum.verify(self.column, data)
        with self.assertRaises(ValueError):
            eels_vacuum.verify(dict(col, reference_ev=ref + 1), data)
        with self.assertRaises(ValueError):
            eels_vacuum.pass_through(self.end, self.energy, mono_ev=np.nan)
        with self.assertRaisesRegex(ValueError, "requires vacuum"):
            run_column("unused", mono=True)

    def test_vacuum_has_its_own_input_identity_without_crystal_files(self):
        profile = load_profile(default_fem_profile())
        silicon = _input_digest(profile)
        with patch("tools.nanoprobe_total_field.eels_column.BUNDLED_SI_CIF", Path("no-crystal.cif")):
            self.assertNotEqual(_input_digest(profile, vacuum=True), silicon)
        for tag, column in ((eels_joint.SCHEMA, self.column), (eels_joint.VACUUM_SCHEMA, {"specimen": {}})):
            with patch.object(eels_joint, "_read", return_value=({"column": column, "schema": tag}, {})):
                with self.assertRaisesRegex(ValueError, "specimen setting"):
                    eels_joint.load_result("in-memory")

    def test_worker_forwards_vacuum_only_on_a_new_column(self):
        with TemporaryDirectory() as root:
            out = Path(root) / "spectrum"
            args = ["eels_joint", str(out), "--vacuum", "--source-seed", "39017"]
            with (
                patch("sys.argv", args),
                patch.object(worker, "limit_worker"),
                patch("temsim.fem.eels_mesh.load"),
                patch("tools.nanoprobe_total_field.eels_column.run_column", side_effect=StopIteration) as run,
                self.assertRaises(StopIteration),
            ):
                worker.main()
            run.assert_called_once_with(
                out.with_name("spectrum-column"), emitted=100_000, vacuum=True, source_seed=39017
            )
            with (
                patch("sys.argv", args + ["--mono"]),
                patch.object(worker, "limit_worker"),
                patch("temsim.fem.eels_mesh.load"),
                patch("tools.nanoprobe_total_field.eels_column.run_column", side_effect=StopIteration) as mono,
                self.assertRaises(StopIteration),
            ):
                worker.main()
            mono.assert_called_once_with(
                out.with_name("spectrum-column"), emitted=100_000, vacuum=True, mono=True, source_seed=39017
            )
            with patch("sys.argv", ["eels_joint", str(out), "--mono"]), patch("sys.stderr", Mock()):
                with self.assertRaises(SystemExit):
                    worker.main()
            for setting in (["--seed", "13"], ["--column", str(root)]):
                with (
                    patch("sys.argv", args + setting),
                    patch("sys.stderr", Mock()),
                    self.assertRaises(SystemExit) as exc,
                ):
                    worker.main()
                self.assertEqual(exc.exception.code, 2)


class EELSSiliconTests(TestCase):
    def test_material_anchor(self):
        material, low, core = si.loss_lengths(200000.0)
        self.assertAlmostEqual(low, 168.0)
        self.assertAlmostEqual(1.0 / (1.0 / low + 1.0 / core), 145.0)
        self.assertEqual(material.plasmon_energy_ev, 16.7)

    def test_empty_and_finite_silicon(self):
        n = 60000
        energy = np.full(n, 300000.0)
        state = np.zeros((n, 2))
        for t in (0.0, 10.0):
            a, stats = si.inelastic(energy, state, t, np.random.default_rng(17))
            self.assertEqual(stats["zero"] + stats["lost_energy"], n)
            empty = (a["plasmon"] + a["ionisation"]) == 0
            self.assertTrue(np.array_equal(a["loss_ev"] == 0.0, empty))
            self.assertTrue(np.all(a["kick"][empty] == 0.0))
            self.assertTrue(np.all(a["loss_ev"][a["ionisation"] > 0] >= 99.2))
            mu = t * (1.0 / stats["plasmon_mfp_nm"] + 1.0 / stats["ionisation_mfp_nm"])
            self.assertAlmostEqual(empty.mean(), np.exp(-mu), delta=0.003)
            if not t:
                self.assertTrue(empty.all())
            else:
                single = (a["plasmon"] == 1) & (a["ionisation"] == 0)
                hist, edges = np.histogram(a["loss_ev"][single], np.arange(10.0, 25.0, 0.5))
                self.assertAlmostEqual(edges[np.argmax(hist)] + 0.25, 16.7, delta=0.9)
                self.assertGreater(stats["plural_plasmon"], 0)

    def test_bragg_sampling_and_seed(self):
        angles, offsets, cdf, info = si.elastic_orders(300000.0, bins=5)
        self.assertEqual(info["normal"], "[110]")
        self.assertAlmostEqual(info["thickness_nm"], 10.0, delta=0.05)
        self.assertTrue(np.all(np.diff(cdf, axis=1) >= -1.0e-12))
        self.assertTrue(np.all(cdf[:, -1] == 1.0))
        self.assertTrue(np.all(offsets[0] == 0.0))
        self.assertGreater(cdf[0, 0], cdf[len(angles) ** 2 // 2, 0])
        self.assertLess(info["max_flux_error"], 1.0e-5)
        end = np.zeros((400, 4))
        e = np.full(len(end), 300000.0)
        state, events, model = si.scatter(end, e)
        repeat = si.scatter(end, e)
        np.testing.assert_array_equal(state, repeat[0])
        np.testing.assert_array_equal(events["loss_ev"], repeat[1]["loss_ev"])
        self.assertGreater(model["diffracted"], 0)
        self.assertGreater(model["lost_energy"], 0)
        self.assertTrue(np.all(end == 0.0))


class EELSRelayTests(TestCase):
    def test_outlet_and_direction_cosines(self):
        length, radius = relay.branch()
        self.assertEqual((length, radius), (39.25, 10.0))
        end = np.array([[0.0, 1.0, 0.3, -0.4]])
        x = relay._drift(end, length)
        np.testing.assert_allclose(x[:, 2:], end[:, 2:] / np.sqrt(0.75))
        np.testing.assert_allclose(x[:, :2], end[:, :2] + length * x[:, 2:])
        with self.assertRaises(ValueError):
            relay._drift(np.array([[0.0, 1.0, 0.6, 0.8]]), length)

    def test_id_order_and_reversal(self):
        paths = FEMRayPaths(np.array([0.0, 1.0]), np.zeros((2, 2, 2)), np.array([1, 6]), np.array([0, 3]))
        joined = _join(
            paths,
            [0],
            np.array([6]),
            np.array([-1]),
            np.array([1.0, 2.0]),
            np.array([[[0.0, 0.0], [3.0, 4.0]]]),
        )
        self.assertEqual(joined["groups"].tolist(), [0, 4])
        with self.assertRaises(ValueError):
            _join(
                paths,
                [0],
                np.array([5]),
                np.array([-1]),
                np.array([1.0, 2.0]),
                np.array([[[0.0, 0.0], [3.0, 4.0]]]),
            )
        d = dict(
            entrance=np.array([[-3.0, 4.0, 0.0, 0.0]]),
            source_ids=np.array([6]),
            incident_ev=np.array([300000.0]),
            energy_ev=np.array([299983.0]),
            current_uA=np.array([0.001]),
            loss_ev=np.array([17.0]),
            specimen_ids=np.array([6]),
            specimen_current_uA=np.array([0.001]),
            specimen_loss_ev=np.array([17.0]),
            specimen_incident_ev=np.array([300000.0]),
            projector_stop=np.array([-1]),
            **joined,
        )
        r = dict(sample=1, passed_projector=1, blocked={}, passed_projector_pA=1000.0)
        validate(r, d)
        for wrong in (
            dict(entrance=-d["entrance"]),
            dict(loss_ev=np.array([0.0])),
            dict(source_ids=np.array([7])),
            dict(energy_ev=np.array([300000.0])),
        ):
            with self.assertRaises(ValueError):
                validate(r, dict(d, **wrong))
