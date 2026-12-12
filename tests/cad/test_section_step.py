"""Small analytic STEP checks with the bundled Gmsh OpenCASCADE backend."""

from hashlib import sha256
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from temsim.cad.geometry import SolidSpec, annulus, box, revolve
from temsim.cad.section_step import export_step


def part(key, shape):
    return SolidSpec(key, "body", "soft_magnetic", shape)


class SectionStepTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "assembly.step"

    def test_touching_components_remain_distinct_named_solids(self):
        # A cylinder split by a conical interface and one axial contact.
        inner = part("insert", revolve([(0, 1), (0, 2), (2, 3), (2, 1)]))
        outer = part("carrier", revolve([(0, 2), (0, 4), (2, 4), (2, 3)]))
        plate = part("plate", annulus(2, 3, 1, 4))
        report = export_step([inner, outer, plate], self.path)
        self.assertTrue(report["verified"])
        self.assertEqual(report["solid_count"], 3)
        self.assertEqual(report["reimported_solid_count"], 3)
        self.assertEqual(report["interference_pairs_checked"], 3)
        self.assertEqual(report["occ_intersections"], 1)
        for key in ("analytic_volume_mm3", "occ_volume_mm3", "reimported_volume_mm3"):
            self.assertAlmostEqual(report[key], 45*math.pi, places=7)
        self.assertEqual(report["sha256"], sha256(self.path.read_bytes()).hexdigest())
        self.assertIn(b"S002_carrier_body", self.path.read_bytes())
        json.dumps(report, allow_nan=False)
        with self.assertRaises(FileExistsError):
            export_step([plate], self.path)
        self.assertEqual(report["sha256"], sha256(self.path.read_bytes()).hexdigest())

    def test_interference_rejects_the_whole_export_and_releases_session(self):
        import gmsh
        first = part("one", annulus(1, 2, 1, 2))
        second = part("two", annulus(1.5, 2.5, 1.5, 2.5))
        with self.assertRaisesRegex(ValueError, "Material overlap.*one.*two"):
            export_step([first, second], self.path)
        self.assertFalse(self.path.exists())
        self.assertFalse(gmsh.isInitialized())

    def test_invalid_input_is_not_published(self):
        for shape in [box([0, 0, 0], [1, 1, 1]), annulus(0, 1, 0, 3), annulus(1, 1, 1, 3)]:
            with self.subTest(shape=shape), self.assertRaises(ValueError):
                export_step([part("bad", shape)], self.path)
        self.assertFalse(self.path.exists())

    def test_existing_session_remains_intact(self):
        import gmsh
        if gmsh.isInitialized():
            self.skipTest("An external Gmsh session is active")
        gmsh.initialize(readConfigFiles=False, interruptible=False)
        self.addCleanup(gmsh.finalize)
        gmsh.model.add("external")
        with self.assertRaisesRegex(RuntimeError, "active Gmsh"):
            export_step([part("one", annulus(1, 2, 1, 2))], self.path)
        self.assertEqual(gmsh.model.getCurrent(), "external")
        self.assertFalse(self.path.exists())
