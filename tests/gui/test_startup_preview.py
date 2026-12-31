"""Startup accepts only verified results and preserves independent editor budgets."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QObject

from temsim.automatic_result import AutomaticResult
from temsim.calculation_manifest import solver_source_identity
from temsim.gui.result_files import ResultFiles
from temsim.gui.startup_preview import editor_settings, initialize_thin_editor, preset_identity, restore_editor_sampling
from temsim.particle_section_io import _load_section_result, archive_section_result, SECTION_PACKAGE_SCHEMA


class StartupTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("temsim.gui.result_files.application_result_library_root", return_value=self.root))
        self.window = QObject()

    def save(self, root, *, method="ideal_thin", digest=None):
        store = AutomaticResult(root)
        editor = dict(method=method, presets=digest or preset_identity(method), rays=4000,
                      step_mm=.02, history_step_mm=1.)
        token = store.begin_save("a"*64, editor=editor)
        editor["rays"] = 10
        path = root / "record.temsection"
        path.write_bytes(b"test only")
        self.assertTrue(store.commit_save(token, dict(path=path, identity="a"*64,
            _package_digest="b"*64, quality="Preview", target_z_mm=10., resumable_through_z_mm=10.,
            saved_at_utc="2026-01-01T00:00:00+00:00")))
        self.assertEqual(store.entry()["editor"]["rays"], 4000)
        return store

    def test_initial_preparation_does_not_override_preferences_or_last_result(self):
        prepared = self.save(self.root/"prepared")
        self.assertEqual(ResultFiles(self.window).startup_entry, prepared.entry())
        self.assertIsNone(ResultFiles(self.window, skip_startup_result=True).startup_entry)
        recent = self.save(self.root, method="ideal_coil")
        self.assertEqual(ResultFiles(self.window).startup_entry, recent.entry())
        recent.set_enabled(False)
        self.assertFalse(ResultFiles(self.window).hold_automatic_preview)
        self.assertIsNone(ResultFiles(self.window).startup_entry)

    def test_changed_working_point_rejects_stale_result_before_loading(self):
        current = self.save(self.root/"prepared")
        self.save(self.root, digest="c"*64)
        result = ResultFiles(self.window)
        self.assertIsNone(result.startup_entry)
        self.assertIn("defaults changed", result.automatic_startup_error)
        self.assertEqual(result._prepared_entry(), current.entry())
        self.assertIsNone(result._prepared_entry())

    def test_only_active_initial_optics_invalidate_preset(self):
        catalog = self.root/"catalog.toml"
        (self.root/"thin_defaults.toml").write_text("a=1")
        def make(field, label):
            catalog.write_text(f'[thin_lens_working_points.nano_probe]\ncalibration_reference="{label}"\n'
                               f'[thin_lens_working_points.nano_probe.lenses.c1]\nfield_t={field}\n')
            return tuple(preset_identity(k, self.root) for k in ("ideal_thin", "ideal_coil"))
        first = make(1, "old")
        self.assertEqual(first, make(1, "updated"))
        second = make(2, "new")
        self.assertNotEqual(first[0], second[0])
        self.assertEqual(first[1], second[1])
        (self.root / "coil_illumination.toml").write_text("[micro_probe]\ncondenser_lens_1=-1")
        coil_changed = make(2, "new")
        self.assertEqual(second[0], coil_changed[0])
        self.assertNotEqual(second[1], coil_changed[1])
        (self.root / "thin_illumination.toml").write_text("[nano_probe]\ncondenser_lens_1=0.1")
        thin_changed = make(2, "new")
        self.assertEqual(coil_changed[1], thin_changed[1])
        self.assertNotEqual(coil_changed[0], thin_changed[0])
        (self.root / "coil_projection.toml").write_text("[objective]\nobjective_lens=12")
        relay_changed = make(2, "new")
        self.assertEqual(thin_changed[0], relay_changed[0])
        self.assertNotEqual(thin_changed[1], relay_changed[1])

    def test_solver_rejects_physics_edits_but_ignores_widget_changes(self):
        gui = self.root/"gui"
        gui.mkdir()
        physics = self.root/"physics.py"
        physics.write_bytes(b"x=1\n")
        with patch("temsim.calculation_manifest.__file__", str(self.root/"calculation_manifest.py")):
            first = solver_source_identity()
            (gui/"visualization.py").write_bytes(b"theme=2")
            physics.write_bytes(b"x=1\r\n")
            self.assertEqual(solver_source_identity(), first)
            physics.write_bytes(b"x=2\n")
            self.assertNotEqual(solver_source_identity(), first)
            physics.write_bytes(b"x=1\n")
            (gui/"calculation_request.py").write_bytes(b"x=3")
            self.assertNotEqual(solver_source_identity(), first)

    def test_reject_old_solver_before_decompressing_arrays(self):
        file = self.root/"input.temsection"
        file.touch()
        with patch("temsim.working_point.archive.WorkingPointArchiveIndex.read") as read:
            index = read.return_value
            index.metadata = {"package_kind": SECTION_PACKAGE_SCHEMA}
            index.snapshot._verify_implementation.side_effect = ValueError("Old solver")
            with self.assertRaisesRegex(ValueError, "Old solver"):
                _load_section_result(file, maximum_unpacked_bytes=1000)
            index.load.assert_not_called()

    def test_damaged_automatic_file_does_not_poison_next_save(self):
        file = self.root/("section-preview-"+"a"*64+".temsection")
        file.write_bytes(b"corrupt")
        with patch("temsim.particle_section_io.section_archive_summary",
                   return_value={"quality": "Preview", "identity": "a"*64}), \
             patch("temsim.particle_section_io.save_section_result") as write, \
             patch("temsim.particle_section_io.checked_section_archive_info",
                   side_effect=[ValueError("invalid file"), {"checked": True}]):
            self.assertFalse(archive_section_result(None, self.root)["reused"])
            self.assertNotEqual(write.call_args.args[1], file)
            self.assertEqual(file.read_bytes(), b"corrupt")

    def test_preview_resolution_does_not_replace_editor_values(self):
        from temsim.optics.column import default_state
        from temsim.assembly.catalog import AssemblyCatalog
        from temsim.gui.calculation_request import apply_request_numerics
        from temsim.calculation_cache import state_model_signature
        state = default_state()
        catalog = AssemblyCatalog()
        initialize_thin_editor(state, catalog, catalog.default_selection())
        state.step_mm, state.electron_gun.emitter.ray_count = .07, 3400
        expected = state_model_signature(state)
        settings = editor_settings(state)
        apply_request_numerics(state, "Preview", 1024, 1.)
        self.assertEqual(state.electron_gun.ray_count, 1024)
        restore_editor_sampling(state, settings)
        self.assertEqual(state.electron_gun.ray_count, 3400)
        self.assertEqual(state.step_mm, .07)
        self.assertEqual(state_model_signature(state), expected)
        with self.assertRaisesRegex(ValueError, "different optical method"):
            restore_editor_sampling(state, dict(settings, method="ideal_coil"))
