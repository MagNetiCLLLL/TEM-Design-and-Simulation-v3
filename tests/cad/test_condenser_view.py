"""The offline section view takes its drawing directly from the supplied solids."""

from dataclasses import replace
import json
import re
import unittest

from temsim.cad.condenser_view import render_html
from temsim.cad.geometry import SolidSpec, annulus, box


class CondenserViewTests(unittest.TestCase):
    def setUp(self):
        self.tube = SolidSpec("tube", "Vacuum tube", "vacuum_tube", annulus(0, 300, 2.88, 9.6))

    def test_case_geometry_and_notes_round_trip_without_script_injection(self):
        ring = SolidSpec("spacer", "Spacer A", "nonmagnetic_housing", annulus(40, 60, 30, 45.375),
                         note="A </script><script> marker")
        html = render_html({"installed": (self.tube,), "split": (self.tube, ring)})
        payload, _ = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
        data = json.loads(payload)
        self.assertEqual(len(data["installed"]), 1)
        self.assertEqual(data["split"][1]["points"], ring.shape["section_zr_mm"])
        self.assertEqual(data["split"][1]["note"], ring.note)

    def test_unsupported_geometry_and_duplicate_keys_are_rejected(self):
        for case in ((), (self.tube, self.tube),
                     (replace(self.tube, shape=box([0, 0, 0], [1, 2, 3])),),
                     (replace(self.tube, shape=annulus(0, float("nan"), 1, 2)),)):
            with self.subTest(case=case), self.assertRaises(ValueError):
                render_html({"installed": (self.tube,), "split": case})

    def test_active_view_selects_b_and_preserves_original_tecnai_label(self):
        from html import unescape
        html = render_html({"installed": (self.tube,), "split_return": (self.tube,)}, dual_gap=True)
        payload, script = re.findall(r"<script[^>]*>(.*?)</script>", html, flags=re.S)
        self.assertEqual(set(json.loads(payload)), {"installed", "split_return"})
        self.assertIn("tecnai\u6781\u9774", unescape(html))
        self.assertIn('const alternative="split_return"', script)
        self.assertIn("show(alternative)", script)
        self.assertNotIn("{{", html)
        self.assertNotIn('href="C1-C2.step"', html)
