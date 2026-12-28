"""The vacuum reference translates the incident beam before Si multislice."""
from types import SimpleNamespace
import unittest

import numpy as np

from temsim.fem.detector_counts import scan_detector
from temsim.fem.si110 import _exit_patterns, _mode_grids, _scan_source, _vacuum_peak_xy_nm
from temsim.fem.tem_exit import silicon_110_unit


class ScanRegistrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Two modes with unequal current and opposite, unequal subpixel
        # displacements. The ray centroid is zero, the vacuum peak is not.
        x, y = np.mgrid[-10:11, -10:11]
        slopes = np.column_stack((x.ravel(), y.ravel()))*.0028
        slopes = slopes[np.linalg.norm(slopes, axis=1) <= .028]
        offset = np.array([.0137, -.0093])*1.e-9
        end = np.vstack([np.column_stack((np.tile(scale*offset, (len(slopes), 1)), slopes))
                         for scale in (1., -3.)])
        rays = dict(end=end, ray_ids=np.arange(len(end)), axial_field_T=0.,
                    energy_eV=np.repeat([299999.9, 300000.1], len(slopes)),
                    current_uA=np.repeat([3.e-5, 1.e-5], len(slopes))/len(slopes))
        source = (rays, silicon_110_unit, 17, 2, 400, .004)
        cls.original = _scan_source(*source)
        cls.registered = _scan_source(*source, register_peak=True)

    def test_one_common_translation_preserves_absolute_current_and_residuals(self):
        modes, atoms, thickness, axis, step, total, metrics = self.registered
        self.assertNotIn("scan_registration", self.original[-1])
        np.testing.assert_array_equal(atoms.positions, self.original[1].positions)
        np.testing.assert_array_equal(axis, self.original[3])
        self.assertEqual((thickness, step, total), (self.original[2], *self.original[4:6]))
        self.assertAlmostEqual(total, 4.e-5)
        record = metrics["scan_registration"]
        self.assertEqual(record["method"], "vacuum-peak-v1")
        self.assertEqual(record["sampled_peak_before_xy_nm"], self.original[-1]["peak_xy_nm"])
        self.assertEqual(record["sampled_peak_before_xy_nm"], [.012, -.008])
        dx, dy = record["applied_shift_xy_nm"]
        np.testing.assert_allclose([dx, dy], [-.01361, .00924], atol=5.e-5)
        np.testing.assert_array_equal([-dx, -dy], record["peak_before_xy_nm"])
        np.testing.assert_allclose(record["peak_after_xy_nm"], [0., 0.], atol=1.e-6)
        q = np.fft.fftshift(np.fft.fftfreq(400, record["pitch_nm"]))
        ramp = np.exp(-2j*np.pi*(dx*q+dy*q[:, None]))
        for mode, original in zip(modes, self.original[0], strict=True):
            np.testing.assert_allclose(mode[0], original[0]*ramp, atol=1.e-16)
            self.assertEqual(mode[1], original[1])
            np.testing.assert_array_equal(mode[2], original[2])
            np.testing.assert_array_equal(mode[3], original[3])

    def test_actual_four_plane_scattering_at_fixed_sites_and_neighbours(self):
        # Only ten points per mode. This ideal angular integral checks the
        # abTEM [x,y] convention, independently of detector shot sampling.
        _, atoms, thickness, axis, step, total, _ = self.original
        neighbours = [(0, 0), (1, 0), (-1, 0), (0, 1), (0, -1)]
        indices = np.array([(8+dy)*len(axis)+x+dx for x in (4, 12) for dx, dy in neighbours])
        columns = np.zeros((2, 2, 5))
        modes = self.original[0] + self.registered[0]
        grids = _mode_grids(modes, atoms, thickness, len(axis), 400, .004, step)
        for k, (pupil, info, _, _, potential, _, _) in enumerate(grids):
            hits = []
            for pattern, _ in _exit_patterns(pupil, info["energy_eV"], potential, .004, axis,
                                             scan_indices=indices):
                hits.extend(np.ravel(pattern.integrate_radial(inner=60., outer=120.).array))
            columns[k//2] += np.reshape(hits, (2, 5))*info["current_uA"]/total
        np.testing.assert_array_equal(columns[0].argmax(axis=1), [2, 2])
        self.assertTrue(np.all(columns[1, :, :1] > columns[1, :, 1:]))

    def test_detector_reports_one_shared_origin_and_rejects_mixed_origins(self):
        modes, _, thickness, axis, _, total, wave = self.registered
        outcome = SimpleNamespace(hit=np.array([True]), stop_index=np.array([-1]))
        tracer = SimpleNamespace(geometry=SimpleNamespace(detector="haadf", stops=()),
                                 trace=lambda *args, **kwargs: outcome)
        projection = dict(calibration=dict(mode="diffraction"))
        probability = np.full((len(axis), len(axis), 1), .005)
        tables = []
        for _, info, _, _ in modes:
            meta = dict(info, wave=wave, cutoff_mrad=140., sample_pA=total*1.e6, pixels=400,
                        pitch_nm=.004, abtem="test", thickness_nm=thickness/10.,
                        transmitted_fraction_range=[.99, 1.])
            tables.append((axis, np.array([60.]), probability, meta))
        _, _, report = scan_detector(tracer, projection, tables)
        self.assertEqual(report["scan_registration"], wave["scan_registration"])
        tables[1][-1]["wave"] = self.original[-1]
        with self.assertRaisesRegex(ValueError, "one scan origin"):
            scan_detector(tracer, projection, tables)

    def test_peak_near_fft_boundary_is_rejected(self):
        vacuum = np.zeros((32, 32))
        vacuum[16, -1] = 1.
        with self.assertRaisesRegex(ValueError, "FFT boundary"):
            _vacuum_peak_xy_nm(vacuum, .004)
