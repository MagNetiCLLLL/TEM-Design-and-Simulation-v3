"""Detector-space response checks independent of the particle transport."""

import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.eels_response import restore, uniform
from temsim.fem.eels_sensor import _peaks
from tools.nanoprobe_total_field.eels_column import _check_mesh
from tools.nanoprobe_total_field.eels_doublet import response_check


class LineResponseTests(unittest.TestCase):
    def test_overlap_preserves_signed_charge(self):
        x = np.linspace(-3, 3, 2048)
        y = np.random.default_rng(5).normal(size=len(x))
        axis, rebinned = uniform(x + 0.001 * x**3, y)
        np.testing.assert_allclose(np.diff(axis), 0.01)
        self.assertAlmostEqual(rebinned.sum(), y.sum(), places=10)
        with self.assertRaises(ValueError):
            uniform(x[::-1], y)

    def test_one_line_control_and_unprescribed_spacing(self):
        x = np.arange(-1000, 1000) * 0.003

        def line(offset):
            z = x - offset
            return 550 * np.exp(-0.5 * (z / 0.12) ** 2) + 90 * np.exp(-0.5 * ((z + 0.15) / 0.16) ** 2)

        reference = line(0)
        for spacing in (None, 0.45, 0.63):
            y = reference.copy() if spacing is None else reference + line(spacing)
            x1, _, _, estimate = restore(x, y, reference)
            peaks = _peaks(x1, estimate, np.ones_like(x1, bool), 0)
            self.assertEqual(len(peaks), 1 if spacing is None else 2)
            if spacing:
                self.assertAlmostEqual(peaks[1]["loss_ev"] - peaks[0]["loss_ev"], spacing, delta=0.03)
            self.assertAlmostEqual(estimate.sum() / y.sum(), 1.0, places=5)
        with self.assertRaises(ValueError):
            restore(x, y, np.zeros_like(x))
        with self.assertRaises(ValueError):
            response_check(None, None, np.arange(16), np.arange(8, 24), None)

    def test_mismatched_column_signatures_rejected(self):
        rec = dict(illumination_sha256="test", projector={})
        lock = dict(mesh_id="normal", mesh_sha256="pinned")
        with patch("temsim.fem.illumination_mesh.verify_inputs", return_value=lock):
            for fake in (
                {},
                dict(lock, field_sha256="stale"),
                dict(lock, mesh_id="other", field_sha256="test"),
            ):
                with self.assertRaisesRegex(ValueError, "illumination mesh"):
                    _check_mesh(dict(rec, illumination_mesh=fake), {})
            with self.assertRaisesRegex(ValueError, "projector mesh"):
                _check_mesh(dict(rec, illumination_mesh=dict(lock, field_sha256="test")), {})
