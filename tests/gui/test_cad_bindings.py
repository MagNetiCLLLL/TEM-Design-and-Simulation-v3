"""Offscreen binding tests for CAD drafts, cell materials and prescribed media."""
import unittest
from types import SimpleNamespace as NS
from PySide6.QtWidgets import QApplication
from temsim.gui.cell_environment_editor import WindowEditor, CellGeometryDialog
from temsim.gui.vacuum_map_page import VacuumMapPage
from temsim.vacuum import VacuumMap, CellWindow
from temsim.component_keys import PROJECTION_CHAMBER_DPA_APERTURE


from temsim.assembly.part_model_document import PartModelDocument
from temsim.coil_reference_metadata import round_coil_operating_point
from temsim.gui.coil_winding_dialog import WindingConfigurationDialog
from temsim.gui.component_dialog import ComponentDialog
from temsim.gui.part_feature_dialog import PartFeatureDialog
from temsim.paths import INSTRUMENT_CONFIG_ROOT
from temsim.vacuum import resolve_cell_layers, resolve_regions


def state():
    gun = NS(exit_plane_z_mm=100., accelerator=NS(mechanical_center_from_tip_mm=30., mechanical_length_mm=20.))
    return NS(vacuum_map=VacuumMap.load(), electron_gun=gun, sample=NS(z_mm=500., inserted=False,
              centre_x_nm=0., centre_y_nm=0., size_x_nm=50., thickness_nm=8.),
              apertures=[NS(key=PROJECTION_CHAMBER_DPA_APERTURE, z_mm=800.)],
              camera=NS(z_mm=900.), fluorescent_screen=NS(z_mm=870.))

PATH = INSTRUMENT_CONFIG_ROOT / "column" / "C3_ProbeCorrector.toml"


class CadBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def vacuum_page(self, model, key):
        page = VacuumMapPage()
        self.addCleanup(page.close)
        page.set_state(model)
        page.select_region(key)
        return page

    def test_unchanged_apply_preserves_transport_and_does_not_emit(self):
        s = state()
        r = next(r for r in s.vacuum_map.regions if r.key == "column")
        r.medium.pressure_mbar = 1.23456789123456e-11
        r.medium.temperature_k = 293.123456789012
        r.medium.removal_cross_section_m2 = 2.123456789123e-22
        r.medium.removal_reference = "Test"
        r.start_offset_mm = 1.234567891234
        before = s.vacuum_map.to_dict()
        page = self.vacuum_page(s, r.key)
        changes = []
        page.changed.connect(changes.append)
        page.display_changed.connect(changes.append)
        self.assertTrue(page.apply(), page.status.text())
        self.assertEqual(s.vacuum_map.to_dict(), before)
        self.assertEqual(changes, [])

    def test_pressure_and_seed_reach_the_resolved_medium(self):
        from scipy.constants import Boltzmann
        s = state()
        page = self.vacuum_page(s, "column")
        changes = []
        page.changed.connect(changes.append)
        page.seed.setText("4294967295")
        page.pressure.setText("0.000003")
        page.temperature.setValue(300.)
        self.assertTrue(page.apply(), page.status.text())
        r = next(r for r in resolve_regions(s, include_disabled=True) if r.key == "column")
        self.assertAlmostEqual(r.medium.number_density_m3() / (3.e-4 / (Boltzmann*300)), 1.)
        self.assertEqual(s.vacuum_map.seed, 2**32 - 1)
        self.assertEqual(changes, ["vacuum_map"])
        page.seed.setText("4294967296")
        self.assertFalse(page.apply())
        self.assertEqual(s.vacuum_map.seed, 2**32 - 1)

    def test_disabled_gradient_ignores_incomplete_pressure_but_active_input_is_checked(self):
        s = state()
        old = s.vacuum_map.cell.end_pressure_mbar
        page = self.vacuum_page(s, "specimen_cell")
        page.gradient.setChecked(True)
        page.end_pressure.clear()
        self.assertFalse(page.apply())
        page.gradient.setChecked(False)
        page.pressure.setText("4")
        self.assertTrue(page.apply(), page.status.text())
        self.assertEqual(s.vacuum_map.cell.end_pressure_mbar, old)
        self.assertEqual(s.vacuum_map.cell.medium.pressure_mbar, 4.)
        page.gradient.setChecked(True)
        page.end_pressure.setText("2.75")
        self.assertTrue(page.apply(), page.status.text())
        self.assertTrue(s.vacuum_map.cell.pressure_gradient_enabled)
        self.assertEqual(s.vacuum_map.cell.end_pressure_mbar, 2.75)

    def test_ideal_vacuum_ignores_invalid_hidden_composition_and_pressure(self):
        s = state()
        page = self.vacuum_page(s, "column")
        page.pressure.clear()
        page.mixture.setText("{")
        page.removal.clear()
        page.phase.setCurrentIndex(page.phase.findData("vacuum"))
        self.assertTrue(page.apply(), page.status.text())
        medium = next(r.medium for r in s.vacuum_map.regions if r.key == "column")
        self.assertEqual(medium.number_density_m3(), 0.)

    def test_window_preset_changes_the_composition_and_its_provenance(self):
        window = CellWindow()
        editor = WindowEditor("Window")
        self.addCleanup(editor.close)
        editor.set_window(window)
        index = next(i for i, row in enumerate(editor.presets, 1) if row["formula"] == "C")
        editor.material.setCurrentIndex(index)
        editor.material.activated.emit(index)
        preset = editor.material.currentData()
        result = editor.window()
        self.assertEqual(result.material, preset["name"])
        self.assertEqual(result.reference, preset["reference"])
        self.assertEqual(result.medium.density_kg_m3, preset["density_kg_m3"])
        self.assertEqual(result.medium.formula, "C")
        self.assertEqual(result.thickness_nm, preset["thickness_nm"])
        self.assertEqual(window.medium.formula, "Si3N4")
        editor.density.setValue(2020.)
        self.assertEqual(editor.window().material, "Custom C")

    def test_cell_geometry_converts_nm_once_and_preview_keeps_the_original(self):
        s = state()
        s.vacuum_map.cell.offset_y_mm = .00012345678912345
        dialog = CellGeometryDialog(s)
        self.addCleanup(dialog.close)
        dialog.inserted.setChecked(True)
        dialog.fields["diameter_mm"].setValue(125.)
        dialog.fields["length_mm"].setValue(220.)
        dialog.fields["offset_x_mm"].setValue(-50.)
        dialog.window_editors["upstream_window"].diameter.setValue(150.)
        dialog.window_editors["upstream_window"].thickness.setValue(22.)
        candidate = dialog.candidate_map()
        self.assertFalse(s.vacuum_map.cell.inserted)
        self.assertEqual(candidate.cell.diameter_mm, .000125)
        self.assertEqual(candidate.cell.offset_x_mm, -.00005)
        self.assertEqual(candidate.cell.offset_y_mm, s.vacuum_map.cell.offset_y_mm)
        self.assertEqual(candidate.cell.upstream_window.diameter_mm, .00015)
        s.vacuum_map = candidate
        layers = sorted(resolve_cell_layers(s), key=lambda layer: layer.start_z_mm)
        self.assertAlmostEqual((layers[0].end_z_mm - layers[0].start_z_mm)*1e6, 22., places=6)
        self.assertAlmostEqual((layers[1].end_z_mm - layers[1].start_z_mm)*1e6, 220., places=6)

    def test_feature_rotation_edits_do_not_round_untouched_machining_dimensions(self):
        original = dict(kind="slot", id="slot1", axis="x", center_mm=[-1.1234567891234, 0., 2.],
                        depth_mm=.00045678912345, width_mm=.1234567890123, length_mm=1., rotation_deg=0.)
        dialog = PartFeatureDialog(original)
        self.addCleanup(dialog.close)
        dialog.values["rotation_deg"].setValue(36.5)
        self.assertEqual(dialog.feature(), dict(original, rotation_deg=36.5))

    def test_component_local_and_global_datum_and_shape(self):
        dialog = ComponentDialog("new", source_path=PATH, module_origins={PATH: 450.})
        self.addCleanup(dialog.close)
        dialog.key_edit.setText("fixture")
        dialog.name_edit.setText("Fixture")
        dialog.center.setText("62.125")
        dialog.coordinates.setCurrentIndex(dialog.coordinates.findData("global"))
        self.assertEqual(float(dialog.center.text()), 512.125)
        dialog.center.setText("550.125")
        dialog.shape.setCurrentIndex(dialog.shape.findData("box"))
        dialog.values["width_mm"].setText("3.125")
        values = dialog.values_to_submit()
        self.assertEqual(values["center_z_mm"], 100.125)
        self.assertEqual(values["width_mm"], 3.125)
        self.assertNotIn("inner_diameter_mm", values)

    def test_winding_draft_reaches_signed_ampere_turns_and_can_be_undone(self):
        document = PartModelDocument(PATH)
        rows = {r["key"]: r for r in document.document["parts"]}
        coil = rows["objective_lens_excitation_coil"]
        key = coil["key"]
        owner = rows[coil["field_source_key"]]
        point = dict(percent=25., polarity=-1, enabled=True)
        dialog = WindingConfigurationDialog(coil, owner, rows, runtime_values=point,
            commit=lambda values: document.configure_winding(key, **values))
        self.addCleanup(dialog.close)
        dialog.interval_turn_counts.setText("580, 581")
        self.assertFalse(dialog.apply_button.isEnabled())
        dialog.interval_turn_counts.setText("580, 580")
        dialog.current_at_100_percent.setText("2.5")
        dialog.apply_button.click()
        result = round_coil_operating_point(document.part(owner["key"]), [document.part(key)], **point)
        self.assertEqual(result["current_a"], -.625)
        self.assertEqual(result["ampere_turns"], -725.)
        self.assertIn("-725 ", dialog.operating_label.text())
        document.undo()
        self.assertFalse(document.dirty)

    def test_ideal_coil_drafts_use_private_currents_and_installed_orientation(self):
        from temsim.editable_auxiliary import set_auxiliary_strength
        from temsim.editable_optics import lens_controls, select_optics_mode, set_coil_current
        from temsim.gui.ideal_current_segments_dialog import IdealCurrentSegmentsDialog
        from temsim.gui.main_window import MainWindow
        from temsim.gui.model_inspector import ModelInspectorPage
        from temsim.gui.multipole_winding_dialog import MultipoleWindingConfigurationDialog
        from temsim.ideal_coil_segments import set_current_segments
        from temsim.multipole_winding import installed_orientation_rad
        from temsim.optics.column import default_state
        from temsim.runtime_parameters import runtime_targets

        s = default_state()
        select_optics_mode(s, "coil")
        objective, hp1 = "objective_lens", "probe_hp1_hexapole"
        lens = next(lens for lens in s.lenses if lens.key == objective)
        lens.percent, lens.polarity = 25., -1
        hp = next(c for c in s.corrector_elements if c.key == hp1)
        hp.orientation_rad += .1
        context = NS(state=s, _runtime_targets=runtime_targets(s))
        rows = {r["key"]: r for r in PartModelDocument(PATH).document["parts"]}
        runtime = MainWindow._geometry_runtime_values(context)
        self.assertEqual(runtime[hp1]["orientation_rad"], installed_orientation_rad(rows[hp1]))
        dialog = WindingConfigurationDialog(rows["objective_lens_excitation_coil"], rows[objective],
                                            rows, runtime_values=runtime[objective])
        self.addCleanup(dialog.close)
        dialog.current_at_100_percent.setText("2.5")
        self.assertIn("2.5 A", dialog.operating_label.text())

        set_coil_current(s, objective, -3.)
        set_auxiliary_strength(s, hp1, x=-.25, y=0.)
        runtime = MainWindow._geometry_runtime_values(context)
        dialog.set_runtime_values(runtime[objective])
        self.assertIn("-3 A", dialog.operating_label.text())
        multipole = MultipoleWindingConfigurationDialog(rows[hp1], rows[hp1], rows, runtime_values=runtime[hp1])
        self.addCleanup(multipole.close)
        self.assertIn("-0.25", multipole.reference.toPlainText())
        segments = IdealCurrentSegmentsDialog(s, objective)
        self.addCleanup(segments.close)
        segments.table.item(0, 5).setText("-1")
        self.assertEqual(float(segments.table.item(0, 7).text()), 3.)
        set_current_segments(s, objective, segments._draft())
        control = lens_controls(s, objective)
        self.assertEqual(control["current_a"], -3.)
        self.assertEqual(control["ampere_turns"], 0.)
        summary = []
        inspector = NS(_state=s, lens=NS(currentData=lambda: objective), current_summary=NS(setText=summary.append))
        ModelInspectorPage._refresh_current_summary(inspector)
        self.assertIn("NI 0 A-turn", summary[0])
        self.assertIn("Master I -3 A", summary[0])
