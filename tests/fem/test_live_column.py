"""Verify the accelerated warm display against the full radial solver."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.interpolate import CubicSpline

from temsim.fem.symmetry import single_order
from temsim.physics.bore_interpolation import CYLINDER_STENCIL, column_samples, inner_coefficients
from temsim.physics.joint_fem_column import RoundFlux
from tools.nanoprobe_total_field import live_column


class LiveColumnTests(unittest.TestCase):
    def test_round_and_arbitrary_windings_match_reference(self):
        rng = np.random.default_rng(9128)
        a, b = rng.standard_normal((2, 37, 8, 32, 3))
        angle = np.arange(32)*(2*np.pi/32)
        direction = np.column_stack((np.cos(angle), np.sin(angle)))
        for x, y in [(-7.184928108717162, -.22), (0., .4), (.32, -1.013)]:
            merged = x*a+y*b
            for project in [False, True]:
                expected = single_order(merged, 0) if project else merged
                actual = live_column._combine(a, b, x, y, direction, project)
                np.testing.assert_array_equal(expected.view(np.uint64), actual.view(np.uint64))

    def test_warm_pair_preserves_axial_and_direct_rings_across_the_gun_boundary(self):
        rng = np.random.default_rng(502)
        z = np.linspace(.453, .69, 137)
        r = np.arange(21)*.00012
        table = dict(z_m=z, radii_m=r, cylinder_stencil=CYLINDER_STENCIL)
        angles = np.arange(32)*(2*np.pi/32)
        direction = np.column_stack((np.cos(angles), np.sin(angles)))
        field = rng.normal(size=(len(z), len(r), 32, 3))
        for rounded in (False, True):
            raw = single_order(field, 0) if rounded else field
            expected = column_samples(table, raw, transverse_rings=4)
            actual = raw.copy()
            for part in (slice(None, 68), slice(68, None)):
                live_column._continue(dict(table, z_m=z[part]), actual[part], direction)
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))

    def test_live_hermite_and_flux_keep_all_knots_and_nonlocal_tails(self):
        rng = np.random.default_rng(843)
        z = .46 + np.cumsum(rng.uniform(.0001, .0005, 207))
        mesh = dict(z=np.linspace(z[0], z[-1], 552), radius=np.ones(551))
        r = np.arange(9)*.0001
        field = rng.normal(size=(len(z), len(r), 32, 3))
        field[:, 0] = field[:, 0, :1]
        data = dict(polar_field_T=field, radii_m=r, z_m=z, cylinder_stencil=CYLINDER_STENCIL)
        span = slice(64, 106)
        worker = live_column.LiveColumn(mesh, np.ones((1, 6)), np.array([0, 551]),
                                        None, SimpleNamespace(span=span, units=[]), False)
        launch = np.zeros((1, 4)), np.array([300000.]), np.zeros(3), np.array([0., 1.]), 1.
        with patch.object(live_column, "column_launch", return_value=launch):
            samples = worker._start(data)
        for first in (True, False, False):
            if not first:
                field[span, 1:] *= -1.00023
                # Changing the direct outer ring also changes the interior flux.
                field[span, -1, :, 2] += 0.03
                reduced = column_samples(dict(data, z_m=z[span]), field[span], transverse_rings=4)
                samples[span] = reduced
            worker._update(samples, first)
            full = column_samples(data)
            raw = CubicSpline(z, full)(worker.nodes)
            expected = inner_coefficients(RoundFlux(z, r, full).apply(worker.nodes, raw))
            np.testing.assert_array_equal(expected.view(np.uint64), worker.inner.view(np.uint64))
