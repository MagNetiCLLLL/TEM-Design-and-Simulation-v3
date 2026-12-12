"""Check FEM state changes, linked geometry and series drives without a field solve."""

import hashlib
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from temsim.fem import profiles
from temsim.gui.fem_excitation_dialog import FEMExcitationDialog
from temsim.gui.fem_geometry_editor import FEMGeometryEditor, PartModelEditorPage
from temsim.gui.lens_tuning_scan import LensTuningScanPage, REFERENCE_SCAN
from temsim.paths import bundled_root


class FEMProfileSafetyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        scripts = bundled_root() / "tools/nanoprobe_total_field"
        with patch.object(sys, "path", [str(scripts), *sys.path]):
            from tools.nanoprobe_total_field import rebuild
        cls.worker = rebuild

    def setUp(self):
        self.path = profiles.default_fem_profile()
        self.point = profiles.load_profile(self.path)

    def test_series_objective_is_checked_in_editor_and_worker(self):
        dialog = FEMExcitationDialog(self.point, profile_path=self.path)
        self.addCleanup(dialog.close)
        packs = {dialog.currents.item(i, 0).text(): dialog.currents.item(i, 1)
                 for i in range(dialog.currents.rowCount())
                 if dialog.currents.item(i, 0).text().startswith("objective_lens/")}
        first, second = packs
        packs[first].setText("-10.25")
        dialog.accept()
        self.assertIsNone(dialog.settings)
        self.assertIn("series windings", dialog.error.text())
        for edits in ({first: -10.25}, {first: -10.25, second: 10.25}):
            with self.assertRaisesRegex(ValueError, "series windings"):
                self.worker.prepare_drives(self.point, {"current_A": edits})
        packs[second].setText("-10.25")
        dialog.accept()
        drives, _ = self.worker.prepare_drives(self.point, dialog.settings)
        self.assertEqual({drives["static_currents_A"][k] for k in packs}, {-10.25})

    def test_profile_change_clears_scan_and_rejects_late_ray_results(self):
        page = LensTuningScanPage()
        self.addCleanup(page.close)
        page.set_fem_profile(self.path)
        self.assertTrue(page.load_result(REFERENCE_SCAN), page.status.text())
        self.assertTrue(page.use_selected.isEnabled())
        self.assertFalse(page.set_fem_profile(self.path))
        self.assertEqual(page.table.rowCount(), 3)
        with patch("temsim.gui.lens_tuning_scan.QThreadPool.globalInstance"):
            page.results.setCurrentWidget(page.ray_page)
        old_key = page._ray_key()
        self.assertIsNotNone(old_key)
        self.assertTrue(page.set_fem_profile(profiles.default_c1_fem_profile()))
        page._rays_ready(old_key, [], "")
        self.assertIsNone(page.report)
        self.assertIsNone(page.report_path)
        self.assertIsNone(page._ray_data)
        self.assertFalse(page.use_selected.isEnabled())
        self.assertFalse(page.ray_diagram_button.isEnabled())
        self.assertFalse(page.result_label.text())
        self.assertFalse(page.evidence.toPlainText())
        self.assertEqual(page.table.rowCount(), 0)
        self.assertEqual(page.ray_choice.count(), 0)
        for plot in (page.caustic, page.landings, page.ray_plot):
            self.assertFalse(plot.listDataItems())

    def test_legacy_solution_rejects_changed_shared_tip(self):
        from temsim.optics.electron_gun.tip_assembly import derived_envelope, model_from_part
        from temsim import shared_tip

        read = shared_tip.raw_document

        def edited(path):
            doc = read(path)
            if Path(path).name == "FEG_tip.toml":
                tip = doc["parts"][0]
                tip["tip_radius_nm"] += 10.
                tip.update(derived_envelope(model_from_part(tip)))
            return doc

        profiles.validate_active_fem_profile(self.point)
        with patch.object(shared_tip, "raw_document", side_effect=edited):
            with self.assertRaisesRegex(ValueError, "definition changed: feg_tip"):
                profiles.validate_active_fem_profile(self.point)

    def test_new_solution_checks_linked_files_with_portable_newlines(self):
        assets = self.point["assets"]
        files = {key: profiles.input_file(self.point, key)
                 for key in ("gun_manifest", "column_manifest", "recording_manifest")}
        for key, path in profiles.linked_fem_definitions(files).items():
            data = path.read_bytes().replace(b"\r\n", b"\n")
            assets[key] = dict(path=str(path), normalize_lf=True, sha256=hashlib.sha256(data).hexdigest())
        profiles.validate_active_fem_profile(self.point)
        for key in ("linked/sources/FEG_tip.toml", "linked/subassemblies/sample_stage.toml"):
            with self.subTest(key=key), patch.dict(assets[key], {"sha256": "0" * 64}):
                with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                    profiles.validate_active_fem_profile(self.point)
        del assets["linked/sources/FEG_tip.toml"]
        with self.assertRaisesRegex(ValueError, "file list"):
            profiles.validate_active_fem_profile(self.point)

    def test_model_inspector_keeps_fem_and_ideal_coil_settings_separate(self):
        with patch.object(PartModelEditorPage, "_render"):
            editor = FEMGeometryEditor(self.point)
            self.addCleanup(editor.close)
            page = editor.page
            page.select_part("objective_lens_excitation_coil")
            winding = page.configure_winding()
            self.assertTrue(winding.current_at_100_percent.isReadOnly())
            self.assertTrue(winding.current_at_100_percent.isHidden())
            self.assertIn("-11.714 A", winding.operating_label.text())
            self.assertEqual(winding.values()["ideal_coil_current_a_at_100_percent"],
                             page.session.part("objective_lens")["ideal_coil_current_a_at_100_percent"])
            winding.interval_turn_counts.clear()
            self.assertFalse(winding.apply_button.isEnabled())
            winding.reject()
            self.assertTrue(page.open_path(profiles.input_file(self.point, "gun_manifest"), selected_key="feg_tip"))
            self.assertTrue(page.tip_emission_button.isHidden())
            self.assertFalse(page.tip_emission_button.isEnabled())
            self.assertIn("Hard-Edge Lens FEM", page.calculation_label.text())
            self.assertGreater(page.dimensions.rowCount(), 0)
            for row in range(page.dimensions.rowCount()):
                item = page.dimensions.item(row, 1)
                if tuple(item.data(Qt.UserRole)[:2]) == ("parts", "feg_tip"):
                    self.assertFalse(item.flags() & Qt.ItemIsEditable)
                    self.assertIn("Fixed FEM tip", item.toolTip())

    def test_external_instrument_does_not_relocate_command_line_worker(self):
        with TemporaryDirectory() as root, patch.dict("os.environ", {"TEMSIM_V3_ROOT": root}), \
                patch("subprocess.run") as execute:
            profiles.run(Path(root) / "new-run", profile_path=self.path)
        command = execute.call_args.args[0]
        self.assertEqual(Path(command[1]), bundled_root() / "tools/nanoprobe_total_field/replay.py")
        self.assertEqual(Path(command[command.index("--profile") + 1]), self.path)
