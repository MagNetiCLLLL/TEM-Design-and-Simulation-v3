"""Ensure shared material assignments reach the right CAD regions and UI controls."""

from copy import deepcopy
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from temsim.cad.catalog import module_catalog
from temsim.component_representation import is_reference_without_material, non_material_role
from temsim.gun_accelerator_geometry import FLOATING_SLEEVE
from temsim.module_manifest import read_document
from temsim.part_materials import (
    material_application_scope, material_for_region, material_region_key, part_material_updates,
)
from temsim.paths import INSTRUMENT_CONFIG_ROOT


def part(filename, key):
    doc = read_document(INSTRUMENT_CONFIG_ROOT / filename)
    return next(row for row in doc["parts"] if row["key"] == key)


class MaterialDomainTests(unittest.TestCase):
    def test_divider_solid_grades_and_edit_aliases(self):
        gun = read_document(INSTRUMENT_CONFIG_ROOT / "gun/FEG.toml")
        stack = next(row for row in gun["parts"] if row["key"] == "feg_accelerator")
        original = deepcopy(stack)
        catalog = module_catalog({**gun, "parts": [stack]})
        solids = {item["region"]: item for item in catalog["solids"]}
        for i in range(1, len(stack["stage_centers_z_mm"]) + 1):
            name = f"magnetic_sleeve_{i}"
            self.assertEqual(material_region_key(stack, name), "magnetic_sleeve")
            self.assertEqual(solids[name]["material"], "permenorm_5000_h2")
            self.assertEqual(solids[name]["material"], solids[name]["parameters"]["material_key"])
        for name in ("magnetic_sleeve_0", "magnetic_sleeve_8", "magnetic_sleeve_01",
                     "exit_anode", "outer_ring_1", "insulator_2"):
            self.assertIsNone(material_region_key(stack, name))
        self.assertEqual(solids["outer_ring_1"]["material"], "electrode")
        self.assertEqual(solids["insulator_2"]["material"], "insulator")
        updates = part_material_updates(stack, "armco_pure_iron", "magnetic_sleeve_3")
        changed = updates[("parts", stack["key"], "material_regions")]
        self.assertEqual(set(changed), {"magnetic_sleeve"})
        self.assertEqual(changed["magnetic_sleeve"]["material_key"], "armco_pure_iron")
        with self.assertRaisesRegex(ValueError, "solid material"):
            part_material_updates(stack, "vacuum", "magnetic_sleeve_3")
        self.assertEqual(stack, original)
        floating = {**stack, "accelerator_guard_geometry": FLOATING_SLEEVE}
        self.assertIsNone(material_region_key(floating, "magnetic_sleeve_1"))
        self.assertIn("floating conductor", material_application_scope(floating))

    def test_the_pole_material_does_not_extend_to_the_tube_or_separator(self):
        filename = "column/C3_ProbeCorrector.toml"
        rows = {row["key"]: row for row in read_document(INSTRUMENT_CONFIG_ROOT / filename)["parts"]}
        pole = rows["objective_upper_pole"]
        self.assertEqual(material_for_region(pole)["material_key"], "armco_pure_iron")
        self.assertIsNone(material_for_region(pole, "terminal_tube"))
        carrier = rows["c1_c2_pole_piece_cartridge"]
        self.assertIsNone(material_region_key(carrier, "nonmagnetic_separator_assumed"))
        self.assertIn("separator remains nonmagnetic", material_application_scope(carrier))
        self.assertIn("no assigned magnetic response", material_application_scope(rows["condenser_lens_1_housing"]))
        channel = next(p for p in rows.values() if non_material_role(p) and not is_reference_without_material(p))
        self.assertIn("winding geometry", material_application_scope(channel))


class MaterialEditorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from PySide6.QtWidgets import QApplication
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def test_draft_does_not_inherit_iron_from_other_part(self):
        from temsim.assembly.part_model_document import PartModelDocument
        from temsim.gui.part_model_editor import PartModelEditorPage

        page = PartModelEditorPage()
        self.addCleanup(page.close)
        page.session = PartModelDocument(INSTRUMENT_CONFIG_ROOT / "column/C3_ProbeCorrector.toml")
        page._selected_key = "objective_upper_pole"
        page._region_changed()
        self.assertEqual(page.material.currentData(), "armco_pure_iron")
        for key in ("condenser_lens_1_housing", "sample_stage"):
            page._selected_key = key
            page._region_changed()
            self.assertIsNone(page.material.currentData())
            self.assertFalse(page.assign_button.isEnabled())
            page.assign_material()
            self.assertFalse(page.session.dirty)
            page.material.setCurrentIndex(page.material.findData("aluminum"))
            self.assertTrue(page.assign_button.isEnabled())
            self.assertFalse(page.session.dirty)

    def test_segmented_sleeve_label_and_implicit_tube_default(self):
        from temsim.gui.pole_materials import PoleMaterialsPage

        page = PoleMaterialsPage()
        self.addCleanup(page.close)
        def set_part(filename, key):
            row = part(filename, key)
            item = SimpleNamespace(key=key, data=row, name=row["name"], source_file=filename,
                                   parent_key=row.get("parent_key"))
            page.set_assembly(SimpleNamespace(parts=[item], root=INSTRUMENT_CONFIG_ROOT))
            return row

        set_part("gun/FEG.toml", "feg_accelerator")
        self.assertIn("segmented", page.target.currentText())
        self.assertIn("divider potential", page.scope.text())
        self.assertEqual(page.material.currentData(), "permenorm_5000_h2")
        pole = set_part("column/C3_ProbeCorrector.toml", "objective_upper_pole")
        page.role.setCurrentIndex(page.role.findData("Terminal vacuum tube"))
        self.assertIn("model default", page.current.text())
        self.assertIsNone(page.material.currentData())
        self.assertFalse(page.save.isEnabled())
        self.assertNotIn("terminal_tube", pole["material_regions"])
