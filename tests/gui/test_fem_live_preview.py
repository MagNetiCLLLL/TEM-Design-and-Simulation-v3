"""Fail closed on disconnected provisional diagrams and altered beam identifiers."""
from hashlib import sha256
from io import BytesIO
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.fem.ray_paths import FEMRayPaths
from temsim.gui.fem_live_preview import unpack
from temsim.gui.fem_live_tuning import _Drive


class PreviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def test_center_tick_restores_the_exact_binary_capture(self):
        for value in (-7.184928108717162, 2.720979778790466, 4.913919159493307, -149.0326446363306):
            row = _Drive(("Projection", "P2"), value)
            sent = []
            row.edited.connect(sent.append)
            row.arm(True, value)
            self.assertFalse(sent)
            row.slider.setValue(5080)
            row.slider.setValue(5000)
            self.assertEqual(sent[-1], value)
            row.close()

    def test_intercepted_and_mismatched_paths_cannot_supply_a_census(self):
        incident = FEMRayPaths(np.array([0., 1.]), np.zeros((3, 2, 2)),
                               np.array([8, 21, 34]), np.array([1, 3, 3]))
        down = FEMRayPaths(np.array([1., 2.]), np.zeros((2, 2, 2)), np.array([21, 34]), np.array([4, 4]))
        xy = down.xy_mm.copy()
        xy[1, -1] = np.nan
        expected = dict(source_ids=down.source_ids, upstream=incident.xy_mm[1:],
                        z_mm=down.z_mm, xy_mm=xy, hit=np.array([True, False]))

        def read(**edits):
            buf = BytesIO()
            np.savez(buf, **(expected | edits))
            raw = buf.getvalue()
            return unpack(raw, sha256(raw).hexdigest(), incident, down)

        front, back = read()
        self.assertEqual(back.groups.tolist(), [4, 5])
        np.testing.assert_array_equal(front.source_ids, back.source_ids)
        for edits in (dict(source_ids=down.source_ids[::-1]), dict(z_mm=down.z_mm+1.),
                      dict(upstream=np.ones((2, 2, 2))), dict(hit=np.array([True, True]))):
            with self.assertRaises(ValueError):
                read(**edits)
        with self.assertRaises(ValueError):
            unpack(b"truncated", "", incident, down)
