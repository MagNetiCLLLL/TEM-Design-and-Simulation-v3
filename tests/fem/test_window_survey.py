"""Mechanical cuts, winding geometry and numerical search controls stay independent."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

from temsim.cad.catalog import native_reconstruction, part_solids
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.module_manifest import read_document
from temsim.paths import INSTRUMENT_CONFIG_ROOT
from tools.nanoprobe_total_field.relay_fit import stratified_indices
from tools.nanoprobe_total_field.window_survey import field_statistics


class SurveyTests(unittest.TestCase):
    def test_airy_reference_is_independent_of_ray_percentiles(self):
        from tools.nanoprobe_total_field.probe_diffraction_reference import airy_reference
        curve = airy_reference(300., 30.)
        self.assertAlmostEqual(curve["wavelength_pm"], 1.96875, places=4)
        self.assertAlmostEqual(curve["central_fraction"], .837785, places=5)
        self.assertAlmostEqual(curve["first_zero_radius_nm"], .04003, places=4)
        self.assertLess(curve["fwhm_nm"], .04)
        self.assertGreater(curve["d95_nm"], .136)
        self.assertLess(airy_reference(300., 33.)["d95_nm"], curve["d95_nm"])
        with self.assertRaises(ValueError):
            airy_reference(300., 0.)

    def test_access_cut_is_mechanical_only(self):
        scripts = Path(__file__).resolve().parents[2] / "tools/nanoprobe_total_field"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from installed_cad import hard_edge_solids
        column = read_document(INSTRUMENT_CONFIG_ROOT / "column/C3_ProbeCorrector.toml")
        rows = {p["key"]: p for p in column["parts"]}
        bridge = rows["objective_yoke_bridge"]
        stage = rows["sample_stage"]
        physical, = part_solids(bridge, rows)
        displayed, = native_reconstruction(bridge, rows)
        magnetic, = hard_edge_solids(bridge, rows)
        self.assertEqual(displayed.shape, physical.shape)
        self.assertEqual(physical.shape["kind"], "difference")
        self.assertEqual(physical.shape["base"], magnetic.shape)
        self.assertEqual(physical.material, magnetic.material)
        geometry = load_profile(input_file(load_profile(default_fem_profile()), "geometry_recipe"))
        stored, = (s for s in geometry["recipe"]["solids"]
                   if geometry["region_names"][int(s["name"][1:])] == "objective_yoke_bridge/body")
        self.assertEqual(magnetic.shape, stored["shape"])
        stage["housing_side_port_diameter_mm"] += 1.
        self.assertNotEqual(physical.shape, part_solids(bridge, rows)[0].shape)
        self.assertEqual(magnetic.shape, hard_edge_solids(bridge, rows)[0].shape)
        bridge["mechanical_inner_diameter_mm"] += 1.
        self.assertNotEqual(magnetic.shape, hard_edge_solids(bridge, rows)[0].shape)
        for key in ("objective_lower_pole", "objective_lens_yoke", "objective_aperture"):
            self.assertEqual(part_solids(rows[key], rows), hard_edge_solids(rows[key], rows))

    def test_weighted_training_keeps_multiplicity(self):
        np.testing.assert_array_equal(stratified_indices([1., 3.], 4), [0, 1, 1, 1])
        for w in ([], [-2., 3.], [np.nan, 4.]):
            with self.assertRaises(ValueError):
                stratified_indices(w, 2)

    def test_axis_and_off_axis_field_deltas_are_distinct(self):
        base = dict(z_m=np.array([.01, .012]), radii_m=np.array([0., .0001]),
                    polar_field_T=np.zeros((2, 2, 4, 3)))
        updated = dict(base, polar_field_T=base["polar_field_T"].copy())
        updated["polar_field_T"][:, :, :, 2] = 2.
        updated["polar_field_T"][0, 1, 3, :2] = [3., -4.]
        row = field_statistics(updated, base)
        self.assertAlmostEqual(row["integral_bz2_T2_mm"], 8.)
        self.assertEqual(row["max_axis_delta_T"], 2.)
        self.assertEqual(row["max_transverse_delta_T"], 5.)
        self.assertEqual(row["ring_um"], 100.)
