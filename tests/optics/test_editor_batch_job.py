"""Regression checks for per-ID batch transport and the editor job hand-off."""

from hashlib import sha256
import json
from pathlib import Path
import tempfile
from time import perf_counter
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from temsim import editor_batch_job as job


def _slice(ids, weight, steps, exit_z=1.):
    n = len(ids)
    history = np.zeros((steps, n, 3))
    history[:, :, 2] = np.linspace(0., exit_z, steps)[:, None]
    return dict(ray_id=np.asarray(ids), weight=np.asarray(weight),
                x_m=np.zeros(n), y_m=np.zeros(n), tx_rad=np.zeros(n), ty_rad=np.zeros(n),
                energy_offset_ev=np.arange(n)*.25, flight_time_s=(1.+np.arange(n))*1.e-9,
                alive=np.ones(n, dtype=bool), stop_z=np.full(n, np.nan),
                component=np.full(n, "", dtype="U16"), display=np.arange(n), history=history)


class BatchTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.state = SimpleNamespace(
            electron_gun=SimpleNamespace(nominal_exit_energy_ev=300000., emitted_current_a=1.e-9,
                                         exit_plane_z_mm=1.),
            sample=SimpleNamespace(z_mm=2.), step_mm=.05, lenses=(), apertures=(),
            recording_planes=[SimpleNamespace(key="screen", inserted=True, z_mm=2.5)])
        self.request = dict(context=dict(method="coil", illumination="nano_probe", mode="diffraction"),
                            step_mm=.05, count=4)
        self.gun = dict(method="coil", count=4, width=2, parts=[(), ()], seconds=.3, exits=3,
                        dependency="source", epoch=1., emitted_current_a=1.e-9)

    def _through_vacuum(self):
        # Non-consecutive IDs and independent time grids exercise both index maps.
        a = _slice([31, 7], [.1, .2], 3)
        b = _slice([9, 4], [.3, .4], 6)
        a["alive"][0] = False
        a["stop_z"][0] = .75
        a["component"][0] = "gun"
        b["tx_rad"][:] = [1.e-6, -3.e-6]
        front = None

        def propagate(state, plan, phase, incident):
            nonlocal front
            if incident:
                self.assertEqual(len(phase), 3)
                np.testing.assert_array_equal(phase[:, 5], [300000.25, 300000., 300000.25])
                np.testing.assert_array_equal(phase[:, 4], [2.e-9, 1.e-9, 2.e-9])
                z = [1., 2.]
                blocked = [1.5, np.nan, np.nan]
                components = ["C2", "", ""]
            else:
                # All six coordinates, including flight time and kinetic energy,
                # must be carried across the vacuum sample without a reset.
                np.testing.assert_array_equal(phase, front)
                z = [2., 3.]
                blocked = [2.5, 2.75]
                components = ["screen", "wall"]
            final = phase + np.array([.001, .0001, -.002, -.0002, 3.e-9, .125])
            if incident:
                front = final[1:].copy()
            return (final, np.isnan(blocked), np.asarray(blocked), np.asarray(components),
                    np.asarray(z), np.stack((phase[:, 0], final[:, 0])),
                    np.stack((phase[:, 2], final[:, 2])))

        with patch.object(job, "_transport", side_effect=propagate):
            result, paths = job._chunk(self.state, job._join([a, b]), ("incident", "post"))
        np.testing.assert_array_equal(result["sample"][2:], front)
        self.assertTrue(np.isnan(result["sample"][:2]).all())
        return result, paths

    def _publish(self, result, paths):
        kept = [(int(result["source_id"][i]), result["component"][i], p) for i, p in paths.items()]
        return job._publish(self.state, self.request, self.gun, self.directory, [result], kept,
                            {"screen": 2.5}, "request", perf_counter())

    def test_weighted_arrivals_and_first_stop_by_id(self):
        result, paths = self._through_vacuum()
        np.testing.assert_array_equal(result["component"], ["gun", "C2", "screen", "wall"])
        np.testing.assert_allclose(result["terminal_mm"][1:],
                                   [[.5, -1., 1.5], [1.5, -3., 2.5], [1.75, -3.5, 2.75]])
        self.assertEqual(paths[0][-1, 2], .75)
        self.assertEqual(len(paths[1]), 4)
        self.assertEqual(len(paths[2]), 8)
        for i in (1, 2, 3):
            np.testing.assert_allclose(paths[i][-1], result["terminal_mm"][i])
            self.assertTrue((np.diff(paths[i][:, 2]) > 0.).all())
        summary = self._publish(result, paths)
        self.assertEqual(summary["specimen"], 2)
        self.assertEqual(summary["detectors"], {"screen": 1})
        self.assertEqual(summary["stops"], {"C2": 1, "wall": 1, "gun": 1})
        self.assertAlmostEqual(summary["specimen_current_pa"], 700.)
        self.assertAlmostEqual(summary["detector_current_pa"]["screen"], 300.)
        for name in ("electrons", "paths"):
            file = self.directory/f"{name}.npz"
            self.assertEqual(summary[name+"_sha256"], sha256(file.read_bytes()).hexdigest())
            with np.load(file, allow_pickle=False) as packet:
                self.assertEqual(dict(zip(packet["source_id"], packet["component"])),
                                 {31: "gun", 7: "C2", 9: "screen", 4: "wall"})
                if name == "paths":
                    for i, source_id in enumerate(packet["source_id"]):
                        lo, hi = packet["offsets"][i:i+2]
                        index = list(result["source_id"]).index(source_id)
                        np.testing.assert_array_equal(packet["points"][lo:hi], paths[index])

    def test_receiver_identity_requires_sample_transmission_and_correct_z(self):
        result, paths = self._through_vacuum()
        for i in (1, 3):
            changed = dict(result, component=result["component"].copy())
            changed["component"][i] = "screen"
            with self.assertRaisesRegex(ValueError, "receiver"):
                self._publish(changed, paths)
        result["source_id"][0] = result["source_id"][1]
        with self.assertRaisesRegex(ValueError, "coverage"):
            self._publish(result, paths)
        self.assertFalse((self.directory/"result.json").exists())

    def test_gun_reuse_checks_clock_current_source_and_column(self):
        with patch("temsim.physics.particle_sections.gun_dependency_signature", return_value="source"), \
                patch("temsim.physics.emission_timing.resolve_emission_time_s", return_value=1.):
            job._verify_gun(self.request, self.state, self.gun)
            for key, value in (("epoch", 2.), ("emitted_current_a", 1.e-10),
                               ("count", 6), ("method", "thin"), ("dependency", "other"),
                               ("width", 0), ("width", 1025), ("width", True)):
                with self.subTest(key=key), self.assertRaises(ValueError):
                    job._verify_gun(self.request, self.state, dict(self.gun, **{key: value}))

    def test_nonvacuum_and_unsupported_methods_are_rejected_before_transport(self):
        self.request["context"]["state"] = {}
        self.state.probe_mode = "nano_probe"
        self.state.projector_mode = "diffraction"
        self.state.simulation_mode = "unified"
        self.state.round_lens_field_model = "copper_coil"
        self.state.sample = SimpleNamespace(specimen_mode="atomic", inserted=True, thickness_nm=20.)
        with patch("temsim.instrument_snapshot.InstrumentSnapshot.from_dict") as restore:
            restore.return_value.restore.return_value = self.state
            with self.assertRaisesRegex(ValueError, "vacuum"):
                job.restore_job(self.request)
            for name, value in (("mode", "imaging"), ("illumination", "micro_probe")):
                with patch.dict(self.request["context"], {name: value}), \
                        self.assertRaisesRegex(ValueError, "operating mode"):
                    job.restore_job(self.request)
            self.request["context"]["method"] = "hard_edge_lens_fem"
            with self.assertRaisesRegex(ValueError, "Invalid batch column"):
                job.restore_job(self.request)

    def _project_fixture(self):
        self.state.electron_gun.emit = lambda n: SimpleNamespace(
            ray_id=np.arange(n), weight=np.full(n, 1./n))
        self.gun["parts"] = []
        self.gun["exits"] = 4
        for i in (0, 2):
            path = self.directory/f"gun-{i:07}.npz"
            np.savez(path, **_slice([i, i+1], [.25, .25], 3))
            self.gun["parts"].append([path.name, job.digest(path), 2, 2])
        self.enterContext(patch.object(job, "restore_job", return_value=self.state))
        self.enterContext(patch.object(job, "_verify_gun"))
        self.enterContext(patch("temsim.physics.instrument_magnetic.active_column_events", return_value=[]))
        self.enterContext(patch("temsim.physics.particle_sections.section_limits", return_value=(1., 3.)))
        self.enterContext(patch("temsim.calculation_manifest.solver_source_identity", return_value="stable"))
        self.enterContext(patch.object(job, "_plan", return_value=SimpleNamespace(unified_runtime=True)))
        return self.request, self.gun, self.directory, self.directory, "hash"

    def test_oversize_unified_histories_fail_before_column_execution(self):
        from temsim.physics import unified_field_particle as fields

        args = self._project_fixture()
        with patch.object(fields, "unified_history_memory_bytes",
                          return_value=fields.MAX_UNIFIED_HISTORY_BYTES+1) as cost, \
                patch.object(job, "_chunk") as chunk, self.assertRaisesRegex(ValueError, "budget"):
            job.project(*args)
        chunk.assert_not_called()
        self.assertEqual(cost.call_args.args[-1], self.gun["width"])
        self.assertEqual(cost.call_args.kwargs["history_policy"], "sampled")

    def test_bad_slice_rejected_even_before_grouped_transport(self):
        from temsim.physics import unified_field_particle as fields

        args = self._project_fixture()
        path = self.directory/self.gun["parts"][0][0]
        with patch.object(fields, "unified_history_memory_bytes", return_value=100), \
                patch.object(job, "_chunk") as chunk:
            with patch.dict(self.gun, width=1), self.assertRaisesRegex(ValueError, "slice"):
                job.project(*args)
            np.savez(path, **_slice([1, 0], [.25, .25], 3))
            with self.assertRaisesRegex(ValueError, "digest"):
                job.project(*args)
            self.gun["parts"][0][1] = job.digest(path)
            with self.assertRaisesRegex(ValueError, "Source IDs"):
                job.project(*args)
            chunk.assert_not_called()
            self.assertFalse((self.directory/"result.json").exists())

    def test_cli_binds_exact_bytes_and_refuses_to_overwrite_results(self):
        raw = json.dumps(self.request, indent=2).encode()
        settings = self.directory/"job.json"
        settings.write_bytes(raw)
        output = self.directory/"output"
        (self.directory/"gun.json").write_text(json.dumps(self.gun), encoding="utf8")
        with patch.object(job, "trace_population") as emit, patch.object(job, "project") as project:
            job.main(settings, output, verified_gun=self.directory)
            emit.assert_not_called()
            self.assertEqual(project.call_args.args[-1], sha256(raw).hexdigest())
            (output/"electrons.npz").write_bytes(b"existing")
            with self.assertRaisesRegex(ValueError, "empty"):
                job.main(settings, output)
            emit.assert_not_called()
            self.assertEqual((output/"electrons.npz").read_bytes(), b"existing")


class ThinColumnTests(unittest.TestCase):
    def test_actual_column_matches_across_partitions(self):
        from temsim.column.state_layout import apply_physical_layout_to_state
        from temsim.editable_optics import select_optics_mode
        from temsim.gui.calculation_request import apply_request_numerics
        from temsim.optics.column import default_state
        from temsim.physics.instrument_magnetic import active_column_events
        from temsim.physics.particle_sections import section_limits

        state = default_state()
        select_optics_mode(state, "thin")
        count = 100_000
        apply_request_numerics(state, "High accuracy", count, .05)
        apply_physical_layout_to_state(state)
        events = tuple(active_column_events(state))
        start, end = section_limits(state)
        mid = state.sample.z_mm
        plans = [job._plan(state, a, b, events, count) for a, b in ((start, mid), (mid, end))]
        # Only a small entrance fixture is needed to exercise production checkpoints.
        a, b = _slice([0, 1], [.1, .2], 5, start), _slice([2, 3], [.3, .4], 3, start)
        a["x_m"][:] = [0., 1.e-9]
        b["x_m"][:] = [-1.e-9, .003]
        for part in (a, b):
            part["history"][-1, :, 0] = part["x_m"] * 1000.
        rows, paths = job._chunk(state, job._join([a, b]), plans)
        np.testing.assert_array_equal(rows["component"], ["flu_screen"]*3 + ["column_wall"])
        z_screen = next(p.z_mm for p in state.recording_planes if p.key == "flu_screen")
        self.assertTrue((rows["sample"][:3, 4] > 2.e-9).all())
        for i in range(3):
            self.assertEqual(paths[i][-1, 2], z_screen)
            self.assertEqual(np.count_nonzero(paths[i][:, 2] == mid), 1)
        for j, part in enumerate((a, b)):
            subset, curves = job._chunk(state, job._join([part]), plans)
            for name, values in subset.items():
                np.testing.assert_array_equal(rows[name][j*2:j*2+2], values)
            for k, curve in curves.items():
                np.testing.assert_array_equal(paths[j*2+k], curve)
