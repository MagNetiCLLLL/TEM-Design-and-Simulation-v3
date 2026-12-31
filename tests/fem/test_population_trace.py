"""Small CPU-only fixtures for weighted full-population accounting and shared observations."""

from contextlib import redirect_stdout
from io import StringIO
import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.optics import relative_crossovers
from tools.nanoprobe_total_field import population_trace as trace


class PopulationTests(unittest.TestCase):
    def test_angular_net_sizes_preserve_one_absolute_current(self):
        self.assertEqual(trace._budgets(100000), [65536, 32768, 1024, 512, 128, 32])
        for count in (0, -16, 48.0, 30):
            with self.assertRaises(ValueError):
                trace._budgets(count)

        def launches(profile, sizes, repeats, seed, **kwargs):
            weights = np.concatenate([np.full(n, 15./n) for n in sizes])
            runs = [dict(emitted=n, seed=seed+i) for i, n in enumerate(sizes)]
            return {}, {}, None, None, runs, weights, None, None

        with patch.object(trace, "prepare_launches", launches):
            mesh, _, _, _, weights, _ = trace.prepare_population(
                {"source_current_uA": 15.}, angular=True, count=48, seed=11)
        np.testing.assert_allclose(weights, np.full(48, 15./48))
        self.assertEqual(mesh["population"]["runs"], [{"emitted": 32, "seed": 11}, {"emitted": 16, "seed": 12}])

    def test_gun_survivors_and_tip_recapture(self):
        def gun(phase, electric, magnetic, stops, z, n, step, gun_exit_m):
            paths = np.zeros((len(phase), len(z), 2), dtype=np.float32)
            return np.array([-1, -2, 0, -1]), np.zeros((4, 10)), paths
        with patch.object(trace, "transport", gun), patch.object(trace, "gun_crossover_report") as cross, \
                redirect_stdout(StringIO()):
            events, _, _ = trace._gun(np.zeros((4, 6)), np.array([1., 3., 5., 6.]), None, None, None, .45, record=True)
        self.assertEqual(len(events), 4)
        self.assertEqual(cross.call_args.args[1].shape, (2, 211, 2))
        np.testing.assert_array_equal(cross.call_args.args[2], [1000., 6000.])

    def test_traces_reuse_one_interpolation_and_preserve_missing_planes(self):
        rays = np.arange(20, dtype=float).reshape(5, 4)
        setup = rays, np.zeros(5), None, None, None, None, 1., False
        mesh = {"z": np.arange(3), "radius": np.ones(2)}

        def kernel(initial, energies, z, radius, obs, *etc):
            xy = np.repeat(initial[:, None, :2], len(obs), axis=1)
            lost = initial[:, 0] == 4.
            xy[lost, 1:] = np.nan
            return initial, np.where(lost, 0, -1), xy

        with patch.object(trace, "column_inputs", return_value=setup) as inputs, \
                patch.object(trace, "_trace_column", side_effect=kernel) as columns, redirect_stdout(StringIO()):
            end, loss, paths = trace._column(mesh, {}, None, np.arange(3), chunk=2)
        inputs.assert_called_once()
        self.assertEqual(columns.call_count, 3)
        np.testing.assert_array_equal(end, rays)
        np.testing.assert_array_equal(loss, [-1, 0, -1, -1, -1])
        self.assertTrue(np.isnan(paths[1, 1:]).all())
        np.testing.assert_array_equal(paths[:, 0], rays[:, :2])

    def test_restricted_rk_outputs_retain_every_native_ring_in_the_flux_integral(self):
        from temsim.physics import joint_fem_column as column
        from temsim.physics.bore_interpolation import CYLINDER_STENCIL

        rng = np.random.default_rng(418)
        radii = np.arange(21)*.000144
        data = rng.normal(size=(15, 21, 32, 3))
        data[:, 0] = data[:, 0, :1]
        mesh = dict(z=np.linspace(.45, .52, 35))
        table = dict(z_m=np.linspace(.45, .52, 15), radii_m=radii, polar_field_T=data,
                     cylinder_stencil=CYLINDER_STENCIL)
        with patch.object(column, "column_launch", return_value=(None,)*5):
            full = column.column_inputs(mesh, table, None)
            trial = column.column_inputs(mesh, table, None, output_rings=10)
        self.assertEqual(full[2][:, :10].tobytes(), trial[2].tobytes())
        self.assertEqual(full[3].tobytes(), trial[3].tobytes())

    def test_unavailable_rk_stencil_replays_entire_block_before_accepting_a_stop(self):
        from tests.fem.test_inner_batch import inputs

        args = inputs(n=21, steps=4)
        initial, energy, z, radius, obs, field, scales, ep, r2, factor, polar, _, _ = args
        initial[14, :2] = .00038, 0.
        radius[0] = .00035
        expected = trace._trace_column(*args)
        self.assertEqual(expected[1][14], 0)

        def prepared(*args, output_rings=None):
            trial = field[:, :4].copy() if output_rings else field
            return initial, energy, trial, scales, ep, r2, factor, polar

        mesh = dict(z=z, radius=radius, batch_fixed_b=True)
        with patch.object(trace, "column_inputs", side_effect=prepared) as build, redirect_stdout(StringIO()):
            actual = trace._column(mesh, {}, None, obs, chunk=8)
        self.assertEqual(build.call_count, 2)
        self.assertTrue(build.call_args_list[0].kwargs["output_rings"])
        self.assertFalse(build.call_args_list[1].kwargs.get("output_rings"))
        for a, b in zip(actual, expected, strict=True):
            self.assertEqual(a.tobytes(), b.tobytes())

    def test_all_modes_use_full_history_but_specimen_uses_only_arrivals(self):
        grid = np.arange(9)*.001 + .45
        profile = dict(specimen_upper_surface_z_mm=grid[-1]*1e3, source_current_uA=15.,
                       solution_sha256="field", source_phase_current_sha256="source",
                       electrode_request_sha256="electric")
        c2 = dict(key="condenser_aperture_2", start_m=grid[2], stop_m=grid[4])
        request = dict(domain=dict(gun_exit_m=grid[0]), rings=[c2])
        entering = np.array([1, 2, 3, 4])
        exits = np.zeros((4, 10))
        exits[:, 2] = grid[0]
        weights = np.array([1., 2., 3., 4., 5.])
        end = np.array([[1e-9, 0., .01, 0.], [0., 0., 0., 0.], [3e-9, 0., .05, 0.], [0., 0., 0., 0.]])
        loss = np.array([-1, 3, -1, 6])
        paths = np.zeros((4, len(grid), 2))
        with patch.object(trace, "input_file", return_value=None), \
                patch.object(trace, "load_profile", side_effect=[dict(request=request), {}]), \
                patch.object(trace, "_column", return_value=(end, loss, paths)), \
                patch.object(trace, "fem_relative_crossover_report", return_value={}) as waist, \
                patch.object(relative_crossovers, "fem_microprobe_regions", return_value={}), \
                patch.object(relative_crossovers, "sampled_relative_crossover_report", return_value={}) as micro:
            data = trace.evaluate_population(profile, dict(z=grid), dict(field_sha="field"), exits, entering,
                                             weights, np.arange(5)//2)
        self.assertEqual(waist.call_count, 2)
        self.assertTrue(waist.call_args.kwargs["large_angle"])
        for record in [*waist.call_args_list, micro.call_args]:
            self.assertIs(record.args[1], paths)
            np.testing.assert_array_equal(record.args[2], weights[entering]*1e3)
        self.assertEqual((data["emitted"], data["gun_exit"], data["C2_transmitted"], data["sample"]), (5, 4, 3, 2))
        self.assertAlmostEqual(data["C2_transmitted_nA"], 11.e3)
        self.assertAlmostEqual(data["transmission_fraction"], 6./15.)
        self.assertAlmostEqual(data["geometric_probe"]["d95_nm"], 8./3.)
        self.assertAlmostEqual(data["geometric_probe"]["rms_radius_nm"], np.sqrt(8./9.))
        json.dumps(data, allow_nan=False)
