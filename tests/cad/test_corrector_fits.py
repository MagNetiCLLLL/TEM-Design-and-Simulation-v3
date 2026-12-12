"""Cross-variant clearance budgets on the configured probe and image hardware."""

from collections import Counter
from copy import deepcopy
import json
from math import cos, pi, sin, tan
import tomllib
import unittest

from temsim.cad.corrector_fits import assess_corrector
from temsim.cad.vacuum_tube import PROFILE
from temsim.paths import bundled_root


class CorrectorFits(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.columns = {}
        for path in (bundled_root() / "configs/instruments/column").glob("*.toml"):
            with path.open("rb") as source:
                doc = tomllib.load(source)
            cls.columns[path.stem] = ({p["key"]: p for p in doc["parts"]}, doc["geometry"])

    def setUp(self):
        self.variant = "C3_ProbeCorrector_BCOR"
        self.rows, self.geometry = deepcopy(self.columns[self.variant])

    def fits(self):
        return {(v["key"], v["check"]): v
                for v in assess_corrector(self.variant, self.rows, self.geometry)}

    def test_every_configuration_and_no_mutation(self):
        totals = Counter()
        for variant, (parts, geometry) in self.columns.items():
            with self.subTest(variant=variant):
                original = deepcopy((parts, geometry))
                rows = assess_corrector(variant, parts, geometry)
                json.dumps(rows, allow_nan=False)
                self.assertEqual(original, (parts, geometry))
                self.assertFalse(any(r["status"] == "error" or r["check"] == "native_geometry" for r in rows))
                if variant in ("C2", "C3"):
                    self.assertEqual(rows, [])
                for row in rows:
                    self.assertEqual(row["variant"], variant)
                    self.assertEqual(row["margin_mm"], min(v["margin_mm"] for v in row["scenarios"]))
                    self.assertGreater(row["scenarios"][0]["margin_mm"], 0.)
                totals.update(r["check"] for r in rows)
        self.assertEqual(totals["dph_inner"], 6)
        self.assertEqual(totals["dph_outer"], 6)
        self.assertEqual(totals["dph_clocking"], 8)
        self.assertEqual(totals["coil_to_root"], 10)

    def test_full_insert_length_and_one_at_a_time_limits(self):
        fit = self.fits()["probe_dph2_coils", "dph_outer"]
        self.assertEqual(fit["status"], "review")
        self.assertAlmostEqual(fit["engagement_mm"], 14.58)
        self.assertAlmostEqual(fit["nominal_mm"], .060)
        case = fit["scenarios"][1]
        self.assertAlmostEqual(case["margin_mm"], -.0045878995)
        self.assertAlmostEqual(case["offset_limit_mm"], .0254121005)
        self.assertAlmostEqual(case["radial_error_limit_per_surface_mm"], .0077060503)
        theta = case["tilt_limit_mrad"] / 1000
        self.assertAlmostEqual(.03 + .02 + 7.29*tan(theta) + 3.94*(1/cos(theta)-1), .06)
        trial = fit["support_trial"]
        self.assertAlmostEqual(trial["margin_mm"], .0004121105)
        self.assertAlmostEqual(trial["original_bond_mm"], .08)
        self.assertAlmostEqual(trial["bond_mm"], .09)
        self.assertEqual(self.rows["probe_dph2_coils"]["winding_support_carrier_thickness_mm"], .04)

    def test_od_change_inside_finite_engagement(self):
        profile = self.geometry[PROFILE]
        profile.insert(next(i for i, (z, _) in enumerate(profile) if z > 694.), [694., 6.14])
        results = self.fits()
        self.assertEqual(results["probe_dph2_coils", "dph_inner"]["status"], "error")
        self.assertAlmostEqual(results["probe_dph2_coils", "dph_inner"]["nominal_mm"], -.01)
        self.assertAlmostEqual(results["probe_dph1_coils", "dph_inner"]["nominal_mm"], .06)

    def test_image_clocking_follows_the_cad_datum_and_real_bands(self):
        fits = self.fits()
        self.assertEqual(fits["image_dph1_coils", "dph_clocking"]["status"], "pass")
        second = fits["image_dph2_coils", "dph_clocking"]
        self.assertEqual(second["status"], "review")
        half_pin = 8.105997779422346/2
        angle = (45.-(120.-84.66420549092487))*pi/180 - .04/26.04
        self.assertAlmostEqual(second["nominal_mm"], 26*sin(angle)-half_pin)
        case = second["scenarios"][1]
        self.assertAlmostEqual(case["clock_limit_deg"], .4227537785)
        self.assertIsNone(case["offset_limit_mm"])
        self.assertIsNone(case["tilt_limit_mrad"])
        self.assertAlmostEqual(fits["image_dph2_coils", "dph_end_turn"]["nominal_mm"], 7.66)
        self.rows["image_hp2_hexapole"]["multipole_winding_basis_angle_deg"] = -84.
        self.assertEqual(self.fits()["image_dph2_coils", "dph_clocking"]["status"], "error")

    def test_third_hexapole_uses_bulk_recipe_and_missing_insert_is_flagged(self):
        del self.rows["probe_dph2_coils"]
        fits = self.fits()
        self.assertEqual(fits["probe_hp2_hexapole", "native_geometry"]["status"], "review")
        self.assertAlmostEqual(fits["image_hp3_hexapole", "coil_window_axial"]["nominal_mm"], 1.76)
        self.assertAlmostEqual(fits["image_hp3_hexapole", "coil_to_root"]["nominal_mm"], 4.74)
        self.assertFalse(any("dph3" in key for key, _ in fits))
