"""Mechanical fits use resolved source geometry without changing the instrument."""

from copy import deepcopy
import json
import unittest

from temsim.cad.source_checks import check_source
from temsim.module_manifest import read_document
from temsim.paths import INSTRUMENT_CONFIG_ROOT


class SourceChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = {}
        for subdir in ("gun", "beam_blanker"):
            for path in (INSTRUMENT_CONFIG_ROOT / subdir).glob("*.toml"):
                doc = read_document(path)
                cls.inputs[path.stem] = ({p["key"]: p for p in doc["parts"]}, doc["geometry"])

    def audit(self, name, **changes):
        rows, geometry = deepcopy(self.inputs[name])
        for key, fields in changes.items():
            rows[key].update(fields)
        before = deepcopy((rows, geometry))
        findings = check_source(name, rows, geometry)
        self.assertEqual(before, (rows, geometry))
        json.dumps(findings, allow_nan=False)
        if not changes:
            self.assertFalse([r for r in findings if r["status"] == "error"])
        return {(r["key"], r["check"]): r for r in findings}

    def test_tip_contact_and_counterbore_floor(self):
        rows = self.audit("FEG")
        self.assertAlmostEqual(rows["feg_emitter_enclosure", "shank_clearance"]["value_mm"], .142429, places=5)
        self.assertEqual(rows["feg_cathode_holder", "shank_contact"]["status"], "review")
        self.assertAlmostEqual(rows["feg_extractor", "extractor_floor"]["value_mm"], .75)
        self.assertAlmostEqual(rows["feg_extractor", "extractor_web"]["value_mm"], .55)
        changed = self.audit("FEG", feg_extractor={"counterbore_depth_mm": .35},
                             feg_emitter_enclosure={"bore_diameter_mm": .2})
        self.assertEqual(changed["feg_extractor", "extractor_floor"]["status"], "error")
        self.assertEqual(changed["feg_emitter_enclosure", "shank_clearance"]["status"], "error")

    def test_sleeve_seats_and_limiting_diameter(self):
        rows = self.audit("FEG")
        self.assertEqual(rows["feg_accelerator", "stack_minimum_id"]["value_mm"], 9.)
        self.assertEqual(rows["feg_accelerator", "sleeve_gap"]["value_mm"], 1.)
        clearance = rows["feg_accelerator", "sleeve_ring_clearance"]
        self.assertEqual(clearance["value_mm"], 46.)
        self.assertIn("permenorm_5000_h2", clearance["detail"])
        changed = self.audit("FEG", feg_accelerator={"sleeve_outer_radius_mm": 55.})
        self.assertEqual(changed["feg_accelerator", "accelerator_geometry"]["status"], "error")

    def test_thermionic_pitch_is_not_clearance(self):
        rows = self.audit("Thermionic")
        self.assertEqual(rows["thermionic_accelerator", "ring_pitch_only"]["status"], "review")
        self.assertNotIn(("thermionic_accelerator", "ring_separation"), rows)
        self.assertAlmostEqual(rows["thermionic_anode_aperture", "anode_centre_distance"]["value_mm"],
                               119. - (42. + 2*320./9))
        changed = self.audit("Thermionic", thermionic_accelerator={"electrode_thickness_mm": 12.})
        self.assertEqual(changed["thermionic_anode_aperture", "anode_stage_clearance"]["status"], "error")

    def test_monochromator_and_coil_seats(self):
        rows = self.audit("FEG_Mono")
        self.assertAlmostEqual(rows["feg_monochromator_slit", "slit_seat"]["value_mm"], .6)
        self.assertEqual(rows["feg_monochromator_wien", "wien_axial_reserve"]["value_mm"], 8.)
        self.assertGreater(rows["feg_stigmator", "stigmator_wall"]["value_mm"], 0.)
        self.assertGreater(rows["feg_deflector", "source_turn_gap"]["value_mm"], 0.)
        changed = self.audit("FEG_Mono", feg_monochromator_slit={"outer_diameter_mm": 47.},
                             feg_stigmator={"gun_stigmator_coil_outer_radius_mm": 52.})
        self.assertEqual(changed["feg_monochromator_slit", "slit_seat"]["status"], "error")
        self.assertEqual(changed["feg_stigmator", "source_coil_geometry"]["status"], "error")

    def test_blanker_uses_hole_not_drift_bore(self):
        rows = self.audit("ElectrostaticBeamBlanker")
        self.assertAlmostEqual(rows["nanopulser_deflector", "blanker_drift"]["value_mm"], 34.95)
        self.assertEqual(rows["nanopulser_aperture", "blanker_opening"]["value_mm"], .2)
        changed = self.audit("ElectrostaticBeamBlanker", nanopulser_aperture={"aperture_radius_mm": .2})
        self.assertEqual(changed["nanopulser_aperture", "blanker_opening"]["status"], "error")
        self.assertEqual(check_source("C3", {}, {}), [])
