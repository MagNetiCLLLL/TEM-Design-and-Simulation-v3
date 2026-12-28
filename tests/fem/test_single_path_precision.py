"""Single-ray position sums must resolve the 1 pm check without growing population histories."""
import unittest

import numpy as np

from temsim.fem.single_electron import _column
from temsim.physics.joint_fem_column import _trace_column, trace_column


class SinglePathPrecisionTests(unittest.TestCase):
    def setUp(self):
        # Two opposite rays separated in magnitude by a few attometres at a rounding boundary.
        y = np.float32(36.62729e-6)
        spacing = float(np.spacing(y))
        mid = float(y) + .5*spacing
        self.xy = np.array([[0., mid+1.e-17], [0., -mid+1.e-17]])
        self.z = np.linspace(0., .01, 5)
        self.r = np.linspace(0., .004, 5)
        self.stop = np.full(4, .003)

    def test_history_precision_does_not_change_trajectory_or_stops(self):
        args = (np.column_stack((self.xy, np.zeros_like(self.xy))), np.full(2, 300000.),
                self.z, self.stop, np.arange(5), np.zeros((9, 5, 12, 3)), self.r,
                np.zeros((9, 4, 4)), self.r**2, -299792458., True)
        end, lost, ordinary = trace_column(*args)
        exact_end, exact_lost, precise = trace_column(*args, precise_paths=True)
        _, _, direct = _trace_column(*args, None, np.zeros((9, 21, 3)))
        np.testing.assert_array_equal(end, exact_end)
        np.testing.assert_array_equal(lost, exact_lost)
        np.testing.assert_array_equal(lost, [-1, -1])
        self.assertEqual(ordinary.dtype, np.float32)
        self.assertEqual(direct.dtype, np.float32)
        self.assertEqual(precise.dtype, np.float64)
        self.assertGreater(abs(ordinary[:, 2, 1].sum()), 1.e-12)
        self.assertLess(abs(precise[:, 2, 1].sum()), 1.e-12)

    def test_single_electron_intermediate_samples_remain_double_precision(self):
        field = dict(z_m=self.z, radii_m=self.r, polar_field_T=np.zeros((5, 5, 12, 3)))
        electric = dict(z=np.linspace(-.0025, .0125, 7), r=self.r, voltage=np.full((5, 7), 300000.))
        gun = np.column_stack((self.xy, np.zeros((2, 3)), np.ones(2)))
        paths = _column(electric, field, gun, self.z, self.stop, ["bore"]*4,
                        stage=None, finished=lambda n: None)
        for (path, stop, _, _), xy in zip(paths, self.xy, strict=True):
            self.assertIsNone(stop)
            np.testing.assert_array_equal(path[:, :2], np.tile(xy, (4, 1)))
