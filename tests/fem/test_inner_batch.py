"""Exercise the specialized polar batch integrator against the reference RK path."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim.physics.bore_interpolation import inner_coefficients
from temsim.physics.fem_inner_batch import trace_batch
from temsim.physics.joint_fem_column import _trace_column


def inputs(n=273, steps=22):
    rng = np.random.default_rng(3103)
    z = np.linspace(.45, .452, steps+1)
    radius = np.arange(6)*.00015
    r2 = np.linspace(0., .001, 8)**2
    fields = rng.normal(size=(2*steps+1, len(radius), 12, 3))*.002
    fields[:, 0] = fields[:, 0, :1]
    fields[:, :, :, 2] += .91
    ep = np.zeros((2*steps+1, len(r2)-1, 4))
    initial = rng.uniform(-1., 1., size=(n, 4))*[7.e-5, 7.e-5, .001, .001]
    energies = rng.uniform(295000., 305000., n)
    aperture = np.full(steps, .002)
    observations = np.arange(steps+1)
    return [initial, energies, z, aperture, observations, fields, radius, ep, r2,
            -299792458., True, None, inner_coefficients(fields)]


class InnerBatchTests(unittest.TestCase):
    def match(self, args, retry, *, vector=False):
        expected = _trace_column(*args)
        with patch("temsim.physics.fem_inner_batch._trace_column", wraps=_trace_column) as reference:
            actual = trace_batch(*args, vector=vector)
        if retry:
            self.assertEqual(reference.call_count, 1)
            self.assertEqual(len(reference.call_args.args[0]), retry)
        else:
            reference.assert_not_called()
        for a, b in zip(actual, expected):
            self.assertEqual(a.shape, b.shape)
            self.assertEqual(a.dtype, b.dtype)
            np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
        return actual

    def test_vector_packets_match_every_bit_with_stops_and_replays(self):
        # Explicit LLVM vectors can be lowered to shorter operations on CPUs
        # without native 512-bit support. Exercise that code on CI as well.
        args = inputs(n=259, steps=29)
        args[0][0, 0] = .00022
        args[0][127, 0] = .00025
        args[0][-1, 0] = .00025
        args[3][8] = 7.e-5
        args[3][15] = 3.e-5
        with patch("llvmlite.binding.get_host_cpu_features", return_value={"avx512f": True}):
            _, loss, _ = self.match(args, 3, vector=True)
        np.testing.assert_array_equal(np.unique(loss), [-1, 8, 15])

    def test_vector_request_falls_back_for_noncontiguous_table_or_cpu(self):
        args = inputs(n=17)
        with patch("llvmlite.binding.get_host_cpu_features", return_value={}):
            self.match(args, 0, vector=True)
        args[-1] = np.asfortranarray(args[-1])
        with patch("llvmlite.binding.get_host_cpu_features", side_effect=AssertionError):
            self.match(args, 0, vector=True)

    def test_vector_rejects_unpadded_packets_and_short_tables(self):
        from temsim.physics.fem_inner_vector import vector_plane
        g = np.zeros((21, 3))
        for width, n, table in [(7, 7, g), (8, 9, g), (8, 2, g[:-1])]:
            with self.assertRaises(ValueError):
                vector_plane(np.ones((6, width)), n, table, g, g, 1.e-6, 1.e-4, -1., .01)

    def test_partial_blocks_and_stops_match_exactly(self):
        args = inputs()
        args[3][6] = 6.e-5
        args[3][12] = 3.e-5
        args[4] = np.array([0, 4, 6, 7, 11, 12, 16, 22])
        endpoint, loss, paths = self.match(args, 0)
        np.testing.assert_array_equal(np.unique(loss), [-1, 6, 12])
        np.testing.assert_array_equal(endpoint[loss >= 0], args[0][loss >= 0])
        self.assertTrue(np.isnan(paths[loss == 6, 3:]).all())

    def test_only_outlying_trajectories_are_retraced(self):
        args = inputs(17)
        args[0][0, 0] = .00021
        args[0][1, 0] = .0011
        args[0][2] = [0., 0., .13, 0.]
        _, loss, _ = self.match(args, 3)
        self.assertEqual(loss[1], -2)

    def test_intermediate_excursion_replays_even_an_intercept(self):
        args = inputs(1, 1)
        args[0][0] = [0., 0., .21, 0.]
        args[3][0] = 5.e-5
        _, loss, _ = self.match(args, 1)
        self.assertEqual(loss[0], 0)

    def test_stage_can_leave_inner_disk_and_return_before_the_step_ends(self):
        args = inputs(1, 1)
        args[0][0] = [0., 0., .08, 0.]
        args[5][:] = [0., 0., 2.45]
        args[12] = inner_coefficients(args[5])
        # Under strong axial rotation the fourth RK evaluation lies
        # outside the disk even though both accepted positions are inside.
        endpoint, loss, _ = self.match(args, 1)
        self.assertEqual(loss[0], -1)
        self.assertLess(np.linalg.norm(endpoint[0, :2]), 1.15*args[6][1])

    def test_nonzero_electric_field_and_contact_requests_use_full_solver(self):
        args = inputs(8)
        args[7][13, 0, 0] = 1.e-9
        self.match(args, 8)
        args[7][:] = 0.
        args[11] = np.full((8, 3), np.nan)
        args[3][2] = 1.e-6
        self.match(args, 8)
        self.assertTrue(np.isfinite(args[11]).all())
