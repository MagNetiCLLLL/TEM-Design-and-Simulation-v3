"""Mechanical checks on all configured columns and deliberately broken interfaces."""

from copy import deepcopy
import math
import tomllib
import unittest

from temsim.cad.column_checks import annulus_interferences, check_column
from temsim.cad.geometry import SolidSpec, annulus, revolve
from temsim.cad.vacuum_tube import PROFILE
from temsim.paths import bundled_root


class ColumnChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.columns = {}
        root = bundled_root() / "configs/instruments/column"
        for path in root.glob("*.toml"):
            with path.open("rb") as source:
                c = tomllib.load(source)
            cls.columns[path.stem] = ({p["key"]: p for p in c["parts"]}, c["geometry"])

    def setUp(self):
        self.variant = "C3_ProbeCorrector"
        self.rows, self.geometry = deepcopy(self.columns[self.variant])

    def computed(self):
        return {(entry["key"], entry["check"]): entry
                for entry in check_column(self.variant, self.rows, self.geometry)}

    def test_all_variants_use_true_material_spans(self):
        self.assertEqual(len(self.columns), 7)
        for variant, (rows, geometry) in self.columns.items():
            with self.subTest(variant=variant):
                before = deepcopy((rows, geometry))
                findings = check_column(variant, rows, geometry)
                self.assertEqual((rows, geometry), before)
                errors = [entry for entry in findings if entry["status"] == "error"]
                if variant == self.variant:
                    self.assertEqual(len(errors), 4)
                    self.assertEqual({x["key"] for x in errors}, {"condenser_lens_3_end_plates"})
                    for item in errors:
                        self.assertEqual(item["check"], "annulus_interference")
                        volume = math.pi*(78**2-48**2)*item["value_mm"]
                        self.assertIn(f"{volume:.6f}", item["detail"])
                else:
                    self.assertEqual(errors, [])
                self.assertTrue(any(x["check"] == "eds_sample_plane" for x in findings))
                self.assertFalse(any(x["key"] == "descan_deflector" for x in findings))

    def test_installed_margins_include_support_layers(self):
        checks = self.computed()
        for key, code, expected in (
            ("condenser_lens_3_upper_pole", "liner_fit", .4),
            ("probe_dph1_coils", "insert_pole_clearance", .06),
            ("probe_dph2_coils", "liner_fit", .06),
            ("objective_upper_pole", "liner_wall", .12),
            ("mini_condenser", "electronics_sleeve_radial", .1),
            ("objective_lens", "pole_face_gap", 5.4),
            ("objective_aperture", "aperture_lower_gap", .2),
            ("condenser_aperture_3", "aperture_mount_clearance", 1.9),
            ("eds_detector_system", "eds_depth", 3.25),
        ):
            self.assertAlmostEqual(checks[key, code]["value_mm"], expected, msg=key)
        self.assertEqual(checks["condenser_lens_1_lower_pole", "liner_fit"]["status"], "review")
        self.assertEqual(checks["probe_hp1_hexapole", "hexapole_material"]["status"], "review")

    def test_mid_span_liner_growth_and_tight_sleeve(self):
        points = self.geometry[PROFILE]
        points.insert(next(i for i, (z, _) in enumerate(points) if z > 694.), [694., 6.18])
        self.rows["objective_upper_electronics_sleeve"]["mechanical_inner_diameter_mm"] = 58.5
        self.rows["probe_tl21_lens"]["pole_gap_mm"] += .05
        self.rows["objective_aperture"]["local_end_z_mm"] += .3
        checks = self.computed()
        for key in (("probe_dph2_coils", "liner_fit"), ("mini_condenser", "electronics_sleeve_radial"),
                    ("objective_aperture", "aperture_lower_gap"), ("probe_tl21_lens", "pole_face_gap")):
            self.assertEqual(checks[key]["status"], "error")
        self.assertAlmostEqual(checks["probe_dph2_coils", "liner_fit"]["value_mm"], -.03)

    def test_seat_contacts_and_stepped_recess_are_not_overlaps(self):
        seat = SolidSpec("seat", "plate", "iron", revolve([
            (0, 1), (0, 5), (4, 5), (4, 4), (2, 4), (2, 2), (4, 2), (4, 1)]))
        fitted = SolidSpec("cover", "pad", "insulator", annulus(2, 4, 2, 4))
        recessed = SolidSpec("cover", "pad", "insulator", annulus(1.8, 4, 2, 4))
        self.assertEqual(annulus_interferences([seat, fitted]), [])
        hit, = annulus_interferences([seat, recessed])
        self.assertAlmostEqual(hit["value_mm"], .2)
        self.assertIn(f"{math.pi*12*.2:.6f}", hit["detail"])
