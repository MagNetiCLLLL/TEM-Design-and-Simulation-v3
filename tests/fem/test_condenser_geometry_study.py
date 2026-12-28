"""Geometry, current conservation and isolation checks for the C1/C2 design study."""

from copy import deepcopy
import json
import unittest

import numpy as np

from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.physics.condenser_geometry_study import Pack, mesh_axes, solve_pair, variants
from tools.nanoprobe_total_field.condenser_geometry_study import REGIONS, study


class GeometryStudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        profile = load_profile(default_fem_profile())
        original = deepcopy(profile)
        cls.report = study(profile, meshes=((4., 170.),))
        cls.original_profile = original
        cls.profile = profile
        cls.sections = cls.report["sections_local_zr_mm"]
        cls.packs = [Pack(**row) for row in cls.report["packs_mm"]]

    def test_installed_geometry_and_operating_point_are_unchanged(self):
        self.assertEqual(self.profile, self.original_profile)
        self.assertEqual(self.report["operating_points"][0], [-10., 0.])
        geometry = load_profile(input_file(self.profile, "geometry_recipe"))
        solids = {geometry["region_names"][int(s["name"][1:])]: s for s in geometry["recipe"]["solids"]}
        for key, name in REGIONS.items():
            self.assertEqual(self.sections["installed"][key], solids[name]["shape"]["section_zr_mm"])
        self.assertEqual(self.report["trial_gaps_local_mm"], [(40., 60.), (190., 210.)])
        split = self.sections["split"]
        with_return = self.sections["split_return"].copy()
        plate = with_return.pop("midplate")
        self.assertEqual(with_return.keys(), split.keys())
        for name in ("yoke1", "yoke2", "end1", "end2"):
            self.assertEqual(with_return[name], self.sections["installed"][name])
        for name in ("carrier1", "middle", "carrier2"):
            self.assertNotEqual(with_return[name], split[name])
            self.assertEqual({r for z, r in with_return[name]}, {30., 42., 45.375})
        for i, bore in enumerate((10., 11.), 1):
            for side in ("entry", "exit"):
                key = f"pole{i}_{side}"
                self.assertEqual(with_return[key][1:-1], split[key][1:-1])
                self.assertEqual(min(r for z, r in with_return[key]), bore)
        self.assertEqual(plate, [[97.5, 45.375], [97.5, 81.], [102.5, 81.], [102.5, 45.375]])
        self.assertLess(self.packs[0].stop, min(z for z, _ in plate))
        self.assertGreater(self.packs[1].start, max(z for z, _ in plate))
        self.assertEqual(min(r for section in split.values() for _, r in section), 9.6)
        self.assertEqual(max(r for section in split.values() for _, r in section), 85.)
        json.dumps(self.report, allow_nan=False)

    def test_integrated_current_per_ampere_equals_turn_count(self):
        r, z = mesh_axes(self.sections, self.packs, 4., 170.)
        area = np.outer(np.diff(r), np.diff(z))
        for pack in self.packs:
            density = pack.density((r[:-1]+r[1:])[:, None]/2, (z[:-1]+z[1:])[None, :]/2)
            self.assertAlmostEqual(float(np.sum(density*area)), pack.turns)

    def test_infeasible_or_intersecting_sections_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "clearance"):
            variants(self.sections["installed"], self.packs, [(12., 32.), (190., 210.)])
        with self.assertRaisesRegex(ValueError, "intersects"):
            axes = mesh_axes(self.sections, self.packs, 4., 170.)
            collision = {"solid": [[10., 60.], [10., 70.], [50., 70.], [50., 60.]]}
            solve_pair(axes, collision, self.packs, self.report["relative_permeability"])

    def test_field_separation_and_optical_leverage_are_distinct(self):
        results = self.report["cases"][0]["results"]
        common, split, plate = (results[k] for k in ("installed", "split", "split_return"))
        self.assertGreater(common["native_cosine"], .99)
        self.assertGreater(split["native_cosine"], .1)
        self.assertLess(split["native_cosine"], .9)
        self.assertLess(abs(plate["native_cosine"]), .01)
        np.testing.assert_allclose(split["native_peak_mm_from_tip"], [500., 650.], atol=2.)
        for result in results.values():
            self.assertLess(max(result["relative_residuals"]), 1.e-7)
        self.assertLess(split["transfer"][0]["condition_number"], common["transfer"][0]["condition_number"])
        self.assertGreater(plate["transfer"][0]["condition_number"], plate["transfer"][1]["condition_number"])


if __name__ == "__main__":
    unittest.main()
