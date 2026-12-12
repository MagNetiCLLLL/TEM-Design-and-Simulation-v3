"""Exercise real Qt inputs and admission without starting a transport worker."""

from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication, QWidget

from temsim.cache_preferences import GIB, MIB, load_cache_preferences
from temsim.gui import calculation_controller as controller
from temsim.gui import calculation_request as request
from temsim.gui import working_point_panel as points
from temsim.gui.cache_settings import CacheSettingsDialog
from temsim.gui.calculate_setup import CalculateSetupDialog
from temsim.gui.current_page_tabs import CurrentPageHeightTabs
from temsim.gui.job_coordinator import JobCoordinator
from temsim.gui.working_point_loader import ArchiveLoader


class CalculationBindings(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def test_setup_applies_validated_edits_once(self):
        sample = NS(stem_image_enabled=False, eds_enabled=False, stem_poisson_enabled=False,
                    eds_poisson_enabled=False, wave_enabled=True, stem_wave_enabled=False,
                    stem_fourdstem_enabled=False)
        vacuum = NS(enabled=False)
        state = NS(sample=sample, vacuum_map=vacuum)
        dialog = CalculateSetupDialog(state)
        changes = []
        dialog.changed.connect(changes.append)
        with patch("temsim.vacuum.resolve_regions") as validate:
            self.assertTrue(dialog.apply())
            self.assertEqual(changes, [])
            self.assertIs(state.vacuum_map, vacuum)
            for key in ("stem", "eds", "eds_poisson", "stem_poisson", "vacuum", "tem"):
                dialog.controls[key][0].click()
            for key in ("tem", "stem_wave", "fourdstem"):
                self.assertFalse(dialog.controls[key][0].isEnabled())
            validate.side_effect = ValueError("invalid map")
            self.assertFalse(dialog.apply())
            self.assertFalse(state.vacuum_map.enabled or sample.stem_image_enabled)
            self.assertTrue(sample.wave_enabled)
            validate.side_effect = None
            self.assertTrue(dialog.apply())
            self.assertTrue(dialog.apply())
        self.assertEqual(changes, ["calculate_setup"])
        self.assertTrue(state.vacuum_map.enabled and sample.eds_enabled and sample.stem_image_enabled)
        self.assertTrue(sample.stem_poisson_enabled and sample.eds_poisson_enabled)
        self.assertFalse(sample.wave_enabled)

    def test_cache_units_defaults_and_admission_caps(self):
        # Three quarters of this RAM rounds UP in the 3-decimal GiB control.
        total = 16 * GIB - 2 * MIB
        with TemporaryDirectory() as tmp, patch("temsim.gui.cache_settings.detect_total_memory_bytes",
                                                return_value=total):
            settings = QSettings(str(Path(tmp) / "limits.ini"), QSettings.Format.IniFormat)
            dialog = CacheSettingsDialog(settings)
            defaults = dialog.preferences
            changes = []
            dialog.preferencesChanged.connect(changes.append)
            self.assertTrue(dialog.apply_preferences())
            self.assertEqual(changes[-1], defaults)
            dialog.disk_cache.setValue(7.5)
            dialog.ray_display_cache.setValue(95.5)
            self.assertTrue(dialog.apply_preferences())
            self.assertEqual(changes[-1].disk_cache_budget_bytes, 15 * GIB // 2)
            self.assertEqual(changes[-1].ray_display_cache_budget_bytes, 191 * MIB // 2)
            self.assertEqual(changes[-1].job_ram_budget_bytes, total * 3 // 4)
            summary = dialog.ram_summary.text()
            dialog.job_ram.setValue(12)
            self.assertNotEqual(summary, dialog.ram_summary.text())
            self.assertFalse(dialog.apply_preferences())
            self.assertEqual(len(changes), 2)
            self.assertEqual(load_cache_preferences(settings, total), changes[-1])
            dialog.restore_defaults()
            self.assertTrue(dialog.apply_preferences())
            self.assertEqual(changes[-1], defaults)

    def test_filtered_checkpoint_cannot_be_restored(self):
        cp = NS(digest="test-id", is_input_design=False, is_metadata_only=False, plane_z_mm=22.,
                metadata={}, snapshot=NS(graph={"nodes": []}), observables={})
        description = dict.fromkeys(("source", "assembly", "mode", "simulation_mode", "date", "compatibility",
                                     "execution", "quality", "physical_validation", "wave_capability"), "test")
        summary = dict(status="test", plane_current_a=2e-12, diameter95_m=3e-6, alpha95_rad=.004)
        with patch.object(points, "solver_source_identity", return_value="test"):
            panel = points.WorkingPointPanel()
        with patch.object(points, "working_point_description", return_value=description), \
                patch.object(points, "checkpoint_sampling_summary", return_value=summary), \
                patch.object(points, "OBSERVABLE_DEFINITIONS", ()), patch.object(panel.sampling, "set_checkpoint") as show:
            panel.add_checkpoint(cp)
            self.assertEqual([float(panel.points.item(0, k).text()) for k in range(4, 8)], [2., 3., 4., 22.])
            restored = []
            panel.restore_requested.connect(lambda *args: restored.append(args))
            panel.restore_button.click()
            panel.filter.setText("not visible")
            panel.restore_button.click()
            self.assertEqual(restored, [(cp, False)])
            self.assertIsNone(panel.selected)
            show.assert_called_with(None)
            self.assertEqual(panel.observables.rowCount(), 0)

    def test_request_resolution_uses_detached_numerics(self):
        for quality, step, applied, history in (("High accuracy", .3, .05, .5), ("High accuracy", .02, .02, .5),
                                                ("Preview", 1., 1., 2.), ("Medium", .25, .25, .5)):
            state = NS(electron_gun=NS(emitter=NS(ray_count=1)))
            request.apply_request_numerics(state, quality, 2000, step)
            self.assertEqual((state.step_mm, state.history_step_mm), (applied, history))
            self.assertEqual(state.electron_gun.emitter.ray_count, 2000)
            self.assertEqual(request.request_numerical_preparation(quality, step)["changed"], step != applied)
        for invalid in (0, -1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                request.resolve_request_step_mm("High accuracy", invalid)

    def test_pending_sections_use_full_execution_identity(self):
        engine = controller.CalculationController(persistent_cache_enabled=False)
        prepared = request.PreparedCalculationRequest(NS(), "model", {"request": "full"}, 4, .05,
                                                      calculation_manifest=object(), memory_estimate=1024)
        errors, workers = [], []
        engine.failed.connect(lambda _, reason: errors.append(reason))
        first = dict(target_z_mm=20., component_keys=("C1",))
        with patch.object(controller, "classical_backend_preflight", return_value=[]), \
                patch.object(controller, "assert_external_input_inventory_unchanged"), \
                patch.object(engine.pool, "start", side_effect=workers.append):
            for section in (None, first, dict(first, target_z_mm=21.), dict(first, component_keys=("C2",)), first):
                generation = engine._begin_request("High accuracy")
                engine._requests[generation]["section_request"] = section
                engine._accept_prepared(generation, "High accuracy", prepared)
        self.assertFalse(errors)
        self.assertEqual(len(workers), 4)
        self.assertEqual(len({w.job_input_identity for w in workers}), 4)
        self.assertEqual(workers[1].section_request, first)
        self.assertEqual(prepared.request_signatures, {"request": "full"})

    def test_optical_preview_reserves_memory(self):
        engine = controller.CalculationController(persistent_cache_enabled=False)
        generation = engine._begin_request("Preview")
        snapshot = NS(electron_gun=NS(exit_plane_z_mm=0.), sample=NS(z_mm=10.),
                      round_lens_field_model="copper_coil", acceleration_enabled=False)
        with patch.object(controller, "prepare_tuning_snapshot"), \
                patch.object(controller, "assert_external_input_inventory_unchanged"), \
                patch.object(controller, "determine_tem_stop_z", return_value=20.), \
                patch.object(engine.pool, "start") as submit:
            engine._dispatch_prepared(snapshot, "Preview", 1024, 1., model_signature="model",
                request_signatures={"request": "optical"}, external_inputs=(), generation=generation, estimate=0)
        self.assertGreater(submit.call_args.args[0].resource_claim.working_bytes, 512 * MIB)

    def test_archive_rejected_before_loading_over_budget(self):
        coordinator = JobCoordinator(ram_budget_bytes=MIB, numerical_threads=1)
        loader = ArchiveLoader(NS(digest="point"), Event(), maximum_unpacked_bytes=MIB)
        failures, finishes = [], []
        loader.signals.failed.connect(failures.append)
        loader.signals.finished.connect(lambda: finishes.append(True))
        with patch.object(coordinator.pool, "start") as start:
            coordinator.submit(self, loader)
            coordinator._dispatch()
            start.assert_not_called()
        self.assertIn("budget", failures[0])
        self.assertEqual(finishes, [True])

    def test_visible_page_controls_tab_height(self):
        tabs = CurrentPageHeightTabs()
        for height in (30, 300):
            page = QWidget()
            page.setMinimumHeight(height)
            tabs.addTab(page, str(height))
        compact = tabs.minimumSizeHint().height()
        tabs.setCurrentIndex(1)
        self.assertEqual(tabs.minimumSizeHint().height() - compact, 270)
