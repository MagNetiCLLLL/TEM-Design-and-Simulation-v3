"""Round-trip checks for mixed CAD material recipes and genuine side-entry ports."""

from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from temsim.cad.assembly_step import export_assembly, find_overlaps
from temsim.cad.geometry import SolidSpec, annulus, box, difference, transformed, union
from temsim.cad.stage_holder import X_ROTATION


def part(key, shape):
    return SolidSpec(key, "body", "soft_magnetic", shape)


def shaft(start, end, radius):
    return transformed(annulus(start, end, 0., radius), rotation=X_ROTATION,
                       offset=(0., 0., 1015.))


class AssemblyStepTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "test.step"

    def test_transverse_port_opens_only_the_positive_side(self):
        shell = annulus(1000., 1030., 20., 22.)
        wall = part("wall", difference(shell, shaft(0., 27., 5.)))
        rod = part("rod", shaft(0., 29., 4.))
        self.assertEqual(find_overlaps([wall, rod]), [])
        for blocked in ([part("uncut", shell), rod], [wall, part("back", shaft(-29., 0., 4.))]):
            rows = find_overlaps(blocked)
            self.assertEqual(len(rows), 1)
            self.assertGreater(rows[0]["volume_mm3"], 0.)
        report = export_assembly([wall, rod], self.path)
        self.assertEqual(report["overlaps"], [])
        self.assertEqual(report["solid_count"], 2)
        self.assertEqual(report["reimported_solid_count"], 2)
        self.assertAlmostEqual(report["occ_volume_mm3"], report["reimported_volume_mm3"], places=5)
        info = report["parts"][1]
        self.assertAlmostEqual(info["reimported_volume_mm3"], 29*math.pi*16, places=6)
        for v, expected in zip(info["centroid_mm"], (14.5, 0., 1015.)):
            self.assertAlmostEqual(v, expected, places=6)
        self.assertEqual(report["sha256"], sha256(self.path.read_bytes()).hexdigest())
        json.dumps(report, allow_nan=False)
        with self.assertRaises(FileExistsError):
            export_assembly([rod], self.path)

    def test_nested_fusion_counterbore_and_disconnected_blocks(self):
        tip = union(annulus(0., 2., 0., 3.), box((10., 0., 1.), (20., 6., 2.)))
        tip = difference(tip, annulus(-1., 3., 0., 1.), annulus(1.5, 3., 0., 2.))
        blocks = difference(box((0., 0., 10.), (10., 3., 2.)), box((0., 0., 10.), (1., 5., 3.)))
        receipt = export_assembly([part("tip", tip), part("support", blocks)], self.path)
        self.assertEqual(receipt["solid_count"], 3)
        self.assertEqual(receipt["interference_pairs_checked"], 3)
        self.assertEqual(len({row["label"] for row in receipt["parts"]}), 3)
        self.assertAlmostEqual(receipt["occ_volume_mm3"], 240 + (9-2-1.5)*math.pi + 54, places=6)

    def test_positive_volume_overlap_requires_explicit_diagnostic_export(self):
        def cube(key, x):
            return part(key, box((x, 0., 1.), (2., 2., 2.)))
        solids = [cube("a", 0.), cube("b", 1.), cube("c", 3.)]
        rows = find_overlaps(solids)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["pair"], ["a/body", "b/body"])
        self.assertAlmostEqual(rows[0]["volume_mm3"], 4.)
        with self.assertRaisesRegex(ValueError, "Material overlaps"):
            export_assembly(solids, self.path)
        self.assertFalse(self.path.exists())
        diagnostic = export_assembly(solids, self.path, reject_overlaps=False)
        self.assertEqual(len(diagnostic["overlaps"]), 1)
        self.assertAlmostEqual(diagnostic["overlaps"][0]["volume_mm3"], 4.)

    def test_invalid_transforms_and_profiles_are_rejected(self):
        shape = annulus(0., 2., 0., 1.)
        reflection = transformed(shape, rotation=((-1., 0., 0.), (0., 1., 0.), (0., 0., 1.)))
        for invalid in (reflection, annulus(0., 3., -1., 2.), box((0., 0., 0.), (1., 0., 2.)),
                        union(), {"kind": "unknown"}):
            with self.subTest(shape=invalid), self.assertRaises(ValueError):
                find_overlaps([part("bad", invalid)])
