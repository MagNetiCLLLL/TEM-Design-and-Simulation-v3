"""Only offer previously executed rays from the requested optics method."""

from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from temsim.gui import calculation_controller as controller


def result(state, key):
    return NS(state_snapshot=state, signatures={"request": key},
              simulation=NS(section_checkpoint=object(), metrics={"section_target_z_mm": 650.}))


class MethodResultIsolationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.thin = NS(simulation_mode="ideal_thin")
        self.coil = NS(simulation_mode="unified", round_lens_field_model="copper_coil")
        self.other = NS(simulation_mode="unified", round_lens_field_model="gaussian")
        self.thin_result = result(self.thin, "thin")
        self.coil_result = result(self.coil, "coil")
        self.engine = controller.CalculationController(
            persistent_cache_enabled=False, displayed_particle_results=lambda: (self.thin_result,))
        self.enterContext(patch.object(controller, "assert_external_input_inventory_unchanged"))
        self.enterContext(patch.object(controller, "prepare_tuning_snapshot"))
        self.enterContext(patch.object(controller, "estimate_calculation_memory_bytes", return_value=1024))
        self.start = self.enterContext(patch.object(self.engine.pool, "start", return_value="test-job"))

    def dispatch(self, state, quality="Preview", *, seed=None, section=None):
        generation = self.engine._begin_request(quality)
        self.engine._requests[generation].update(seed_result=seed, section_request=section)
        self.start.reset_mock()
        self.engine._dispatch_prepared(
            state, quality, 1024, .05, model_signature="model", request_signatures={"request": "new"},
            external_inputs=(), generation=generation, estimate=1024, calculation_manifest=object())
        self.start.assert_called_once()
        return self.start.call_args.args[0].existing_result

    def test_preview_uses_latest_matching_method_only(self):
        self.engine._cache_tuning_result("Preview", self.coil_result)
        self.engine._cache_tuning_result("Preview", self.thin_result)
        # Even a colliding request key must not admit the wrong executor.
        self.engine._cache_tuning_result("Preview", result(self.other, "new"))
        self.engine._loaded_tuning_sections["Preview", "archive"] = self.thin_result
        self.assertIs(self.dispatch(self.coil), self.coil_result)
        self.assertIs(self.dispatch(self.thin), self.thin_result)
        self.assertIsNone(self.dispatch(self.coil, "Medium"))

    def test_high_accuracy_and_section_candidates_filter_before_ranking(self):
        self.engine._high_cache.update(coil=self.coil_result, thin=self.thin_result)
        self.engine._loaded_section_seeds["High accuracy", "archive"] = self.thin_result
        self.assertEqual(self.engine.completed_high_accuracy_results(self.coil), (self.coil_result,))
        with patch.object(self.engine, "_seed_reuse_score", return_value=1) as score:
            for section in (None, dict(target_z_mm=40., component_keys=("C1",))):
                self.assertIs(self.dispatch(self.coil, "High accuracy", section=section), self.coil_result)
            self.assertTrue(all(call.args[0] is self.coil_result for call in score.call_args_list))
            self.assertIsNone(self.dispatch(self.other, "High accuracy"))

    def test_foreign_display_and_archive_do_not_validate_or_extend_particle_growth(self):
        self.engine._loaded_section_seeds["High accuracy", "archive"] = self.thin_result
        self.engine._cache_tuning_result("Preview", result(self.other, "other"))
        with (patch("temsim.physics.incremental_particles.validate_particle_count_growth") as check,
              patch("temsim.physics.incremental_particles.can_extend_particle_result") as extend):
            self.assertIsNone(self.dispatch(self.coil))
            check.assert_not_called()
            extend.assert_not_called()
        self.assertIsNone(self.engine._incremental_particle_seed(self.coil, {}, self.thin_result))

    def test_explicit_seeds_require_the_captured_method(self):
        for foreign in (self.thin_result, result(self.other, "other"), result(None, "missing")):
            with self.assertRaisesRegex(ValueError, "different optics method"):
                self.dispatch(self.coil, seed=foreign)
            self.start.assert_not_called()
        self.assertIs(self.dispatch(self.coil, seed=self.coil_result), self.coil_result)
