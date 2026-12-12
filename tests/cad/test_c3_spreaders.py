"""C3 heat-spreader geometry, isolation and material evidence."""

from copy import deepcopy
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from temsim.cad.assembly_step import export_assembly
from temsim.cad.c3_spreaders import c3_spreader_trial
from temsim.cad.fit_trials import c3_trial
from temsim.module_manifest import read_document
from temsim.paths import INSTRUMENT_CONFIG_ROOT


class C3SpreaderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        doc = read_document(INSTRUMENT_CONFIG_ROOT / "column/C3_ProbeCorrector.toml")
        cls.rows = {p["key"]: p for p in doc["parts"]}

    def test_replaces_only_four_passive_layers(self):
        rows = deepcopy(self.rows)
        before, after, info = c3_spreader_trial(rows)
        self.assertEqual(rows, self.rows)
        self.assertEqual(before, c3_trial(rows)[0])
        unchanged = [s for s in before if s in after]
        self.assertEqual(len(before), len(unchanged)+4)
        self.assertEqual(len(after), len(before))
        for s in before:
            if s not in unchanged:
                self.assertEqual(s.key, "condenser_lens_3_housing")
                self.assertIn(s.material, ("insulator", "copper_cooling_plate"))
        self.assertEqual(info["removed_iron_mm3"], 0)
        self.assertEqual(info["yoke_clearance_mm"], .5)
        self.assertEqual(info["intervals_mm"], [[389., 413.], [517., 541.]])
        self.assertAlmostEqual(info["original_contact_mm2"], 2*math.pi*(78**2-48**2))
        self.assertAlmostEqual(info["winding_contact_mm2"], 2*math.tau*78*24)
        self.assertLess(info["copper_contact_mm2"], 2*math.tau*78.5*24)
        self.assertGreater(info["slit_removed_mm3"], 2*24*1*2)

    def test_slit_and_volume_match_step(self):
        before, after, info = c3_spreader_trial(self.rows)
        for s in after:
            if s.region.endswith("_spreader"):
                self.assertEqual(s.status, "engineering_reconstruction_not_oem")
                cutter, = s.shape["tools"]
                self.assertEqual(cutter["center_mm"][0], 0)
                self.assertEqual(cutter["center_mm"][1], cutter["size_mm"][1]/2)
        with TemporaryDirectory() as folder:
            receipt = export_assembly(after, Path(folder) / "trial.step")
        self.assertEqual(receipt["overlaps"], [])
        self.assertEqual(receipt["reimported_solid_count"], len(before))
        copper = [p for p in receipt["parts"] if p["material"] == "copper_cooling_plate"]
        self.assertEqual(len(copper), 2)
        self.assertTrue(all(p["centroid_mm"][1] < 0 for p in copper))
        measured = sum(p["reimported_volume_mm3"] for p in copper)
        self.assertAlmostEqual(measured, info["spreader_copper_mm3"], places=5)
        self.assertAlmostEqual(info["copper_change_percent"],
                               100*(measured/info["original_copper_mm3"]-1), places=7)

    def test_respects_custom_inputs_and_rejects_impossible_fits(self):
        _, _, trial = c3_spreader_trial(self.rows, width_mm=10., setback_mm=1., slit_mm=2.)
        self.assertEqual(trial["intervals_mm"], [[389.5, 399.5], [530.5, 540.5]])
        for params in (dict(width_mm=76.), dict(width_mm=-1.), dict(setback_mm=0.),
                       dict(setback_mm=math.inf), dict(width_mm=True), dict(slit_mm=0.),
                       dict(slit_mm=157.), dict(slit_mm=math.nan)):
            with self.subTest(params=params), self.assertRaises(ValueError):
                c3_spreader_trial(self.rows, **params)
        rows = deepcopy(self.rows)
        rows["condenser_lens_3_yoke"]["mechanical_inner_diameter_mm"] = 161.
        with self.assertRaisesRegex(ValueError, "radial clearance"):
            c3_spreader_trial(rows)
        del rows["condenser_lens_3_end_plates"]
        with self.assertRaisesRegex(ValueError, "end-plate assembly"):
            c3_spreader_trial(rows)
