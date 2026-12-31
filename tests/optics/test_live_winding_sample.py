"""Exact field samples and vacuum boundaries for repeated Ideal Coil tuning."""
from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from temsim.ideal_transverse_segments import SCHEMA
from temsim.physics import transverse_coil_field as winding
from temsim.physics.lens_field_provider import CoordinateRegistration


def _saddle():
    coil = dict(family="saddle", coil_index=1, station_index=0, group="x",
                current_sign=1, azimuth_deg=0., center_z_mm=0.,
                start_z_mm=-2., end_z_mm=2., inner_radius_mm=4., outer_radius_mm=6.,
                span_deg=70., band_mm=.6, window_half_angle_rad=.4)
    return winding.TransverseCoilPotential("ac_deflector:0", (coil,), 10, (.04, 0.),
                                           pack_order=3, path_order=4)


def _hexapole():
    coils = tuple(dict(family="radial_rectangle", coil_index=i+1, station_index=0,
                       group="x", current_sign=(-1)**i, azimuth_deg=60.*i, center_z_mm=0.,
                       radial_start_mm=4., radial_end_mm=6., outer_width_mm=4.,
                       outer_height_mm=6., window_width_mm=2., window_height_mm=4.)
                  for i in range(6))
    segments = [dict(turn_count=5, radial_fraction=(i*.5, (i+1)*.5),
                     nested_fraction=(0., 1.), current_ratio=ratio)
                for i, ratio in enumerate((1.2, .8))]
    return winding.TransverseCoilPotential(
        "probe_hp1_hexapole", coils, 10, (.04, 0.), pack_order=3, path_order=4,
        provenance={"multipole_order": 3}, current_segments=dict(schema=SCHEMA, segments=segments))


class WindingSampleTests(unittest.TestCase):
    def test_basis_reuse_and_replaced_drive(self):
        # No axial cutoff, including a remote observation after a drive edit.
        points = np.array([[0., 0., 0.], [.0002, -.0003, .002], [.0004, .0001, 2.8]])
        for potential in (_saddle(), _hexapole()):
            with self.subTest(key=potential.source_id), patch.object(
                    winding, "potential_weighted_nodes", wraps=winding.potential_weighted_nodes) as build:
                record = potential.to_dict()
                cold = potential.sample(points)
                cold_jet = potential.sample_jet(points)
                for method, expected in ((potential.sample, cold), (potential.sample_jet, cold_jet)):
                    for key, field in method(points).items():
                        self.assertEqual(field.tobytes(), expected[key].tobytes())
                self.assertEqual(build.call_count, 1)
                self.assertEqual(record, potential.to_dict())
                nodes, weights, _ = winding._active_basis(potential)
                for array in (nodes, weights):
                    with self.assertRaises(ValueError):
                        array.setflags(write=True)
                reversed_drive = replace(potential, currents_a=(-.04, 0.))
                negative = reversed_drive.sample(points)
                self.assertEqual(build.call_count, 2)
                for key, field in cold.items():
                    np.testing.assert_array_equal(negative[key], -field)
                    self.assertEqual(potential.sample(points)[key].tobytes(), field.tobytes())
                self.assertGreater(np.max(np.abs(cold["B_t"][-1])), 0.)

    def test_bore_guard_keeps_local_winding_boundaries(self):
        pose = CoordinateRegistration((-.005, 0., 0.),
                                      ((1., 0., 0.), (0., 0., -1.), (0., 1., 0.)))
        for potential, boundary in ((_saddle(), .002), (_hexapole(), .003)):
            for current in (0., .04):
                with self.subTest(key=potential.source_id, current=current):
                    placed = replace(potential, registration=pose, currents_a=(current, 0.))
                    # The local winding falls on the laboratory axis. An open
                    # window and a point just past the face must stay valid.
                    through = [[0., 0., 0.], [0., -np.nextafter(boundary, np.inf), 0.]]
                    for method in (placed.sample, placed.sample_jet):
                        method(through)
                        with self.assertRaisesRegex(ValueError, "occupied winding pack"):
                            method([*through, [0., -boundary, 0.]])

    def test_quadrature_budget_still_applies_on_axis(self):
        invalid = replace(_hexapole(), pack_order=64, path_order=64)
        with self.assertRaisesRegex(ValueError, "quadrature-node budget"):
            invalid.sample([[0., 0., 0.]])
