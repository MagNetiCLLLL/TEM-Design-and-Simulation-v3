"""Method changes must leave the editor and live FEM page consistent."""
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from PySide6.QtWidgets import QApplication, QFileDialog, QLabel

from temsim.gui.diagnostic_tabs import MagneticFieldView
from temsim.gui.illumination_controls import IlluminationBar
from temsim.gui.main_window import MainWindow
from temsim.gui.simulation_menu import SimulationMenu


class MethodGuardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        # Exercise the live selectors and signal handlers without startup files.
        window = self.window = Mock()
        window.state = SimpleNamespace(
            simulation_mode="ideal_thin", round_lens_field_model="gaussian",
            nanoprobe_range="normal", lens_field_map_descriptors={"C1": {"source_path": "mock.csv"}},
        )
        window._material_fields_active = True
        window.fem_page.illumination_mode = "nano_probe"
        window.fem_page.trial_directory = None
        window._editable_ray_toolbar_actions = []
        window._state_operating_mode_keys.return_value = (None, None)
        window.simulation_mode_label = QLabel()
        window.workspace.viewing_single_electron.return_value = False
        window.workspace.viewing_lens_current_scan.return_value = False
        self.menu = window.simulation_menu = SimulationMenu()
        self.bar = window.workspace.illumination_bar = IlluminationBar()
        for widget in (self.menu, self.bar, window.simulation_mode_label):
            self.addCleanup(widget.close)
        for name in ("_can_edit_lens_field_maps", "_refresh_simulation_mode", "_sync_illumination",
                     "_editor_session",
                     "_refresh_ray_toolbar_context", "set_simulation_mode",
                     "_import_lens_field_map", "_clear_lens_field_map"):
            setattr(window, name, getattr(MainWindow, name).__get__(window))
        self.menu.mode_requested.connect(window.set_simulation_mode)
        window._editor_sessions = {}
        self.bar.method_requested.connect(window.set_simulation_mode)
        window._refresh_simulation_mode()

    def test_failed_shutdown_keeps_both_selectors_and_editor_unchanged(self):
        window = self.window
        window.fem_page.shutdown.return_value = False
        with patch("temsim.gui.main_window.select_optics_mode") as select:
            for control in ("menu", "toolbar"):
                with self.subTest(control=control):
                    if control == "menu":
                        self.menu.mode_actions["coil"].trigger()
                    else:
                        self.bar.method.setCurrentIndex(self.bar.method.findData("coil"))
                        self.bar.method.activated.emit(self.bar.method.currentIndex())
                    self.assertTrue(window._material_fields_active)
                    self.assertIs(self.menu.mode_group.checkedAction(), self.menu.mode_actions["hard_edge_lens_fem"])
                    self.assertEqual(self.bar.method.currentData(), "hard_edge_lens_fem")
                    self.assertEqual(window.state.simulation_mode, "ideal_thin")
                    select.assert_not_called()
                    window._set_editable_instrument_access.assert_not_called()
                    window.schedule_preview.assert_not_called()
        self.assertEqual(window.fem_page.shutdown.call_count, 2)
        window.fem_page.start.assert_not_called()

    def test_failed_editor_load_reactivates_the_stopped_fem_page(self):
        window = self.window
        window.fem_page.shutdown.return_value = True
        with patch("temsim.gui.main_window.select_optics_mode", side_effect=ValueError("invalid settings")):
            self.menu.mode_actions["thin"].trigger()
        window.fem_page.start.assert_called_once_with()
        self.assertTrue(window._material_fields_active)
        self.assertEqual(self.bar.method.currentData(), "hard_edge_lens_fem")
        self.assertIs(self.menu.mode_group.checkedAction(), self.menu.mode_actions["hard_edge_lens_fem"])
        window._show_error.assert_called_once_with("invalid settings")

    def test_successful_exit_stops_fem_before_editing(self):
        window = self.window
        calls = []
        window.fem_page.shutdown.side_effect = lambda: calls.append("stop") or True

        def select(state, key):
            calls.append(key)
            state.simulation_mode = "unified"
            state.round_lens_field_model = "copper_coil"

        with patch("temsim.gui.main_window.select_optics_mode", select), patch(
                "temsim.gui.main_window.default_state", return_value=SimpleNamespace(
                    nanoprobe_range="normal", _resolved_assembly=window.assembly)):
            self.menu.mode_actions["coil"].trigger()
        self.assertEqual(calls, ["stop", "coil"])
        self.assertFalse(window._material_fields_active)
        self.assertEqual(self.bar.method.currentData(), "coil")
        self.assertIs(self.menu.mode_group.checkedAction(), self.menu.mode_actions["coil"])
        window.schedule_preview.assert_called_once_with("simulation_mode")

    def test_map_actions_and_delayed_signals_require_a_legacy_profile(self):
        window = self.window
        page = window.workspace.magnetic_field = MagneticFieldView()
        self.addCleanup(page.close)
        # Deliver plot alignment timers while this test still owns the field view.
        self.addCleanup(self.app.processEvents)
        page.field_map_import_requested.connect(window._import_lens_field_map)
        page.field_map_clear_requested.connect(window._clear_lens_field_map)
        page._state_snapshot = window.state
        page.field_map_lens.addItem("C1", "C1")
        page.field_map_provenance.setCurrentIndex(1)
        page.field_map_polarity.setCurrentIndex(1)
        window._material_fields_active = False
        window.state.simulation_mode = "custom"
        window._refresh_simulation_mode()
        self.assertTrue(page.field_map_controls.isEnabled())
        with patch.object(QFileDialog, "getOpenFileName", return_value=("", "")) as choose:
            for mode, model, fem in (("ideal_thin", "gaussian", False), ("unified", "copper_coil", False),
                                     ("custom", "gaussian", True)):
                with self.subTest(mode=mode, fem=fem):
                    window.state.simulation_mode = mode
                    window.state.round_lens_field_model = model
                    window._material_fields_active = fem
                    window._refresh_simulation_mode()
                    page.field_map_reference.setValue(page.field_map_reference.value() + 1)
                    page._refresh_field_map_status()
                    self.assertFalse(page.field_map_import.isEnabled())
                    self.assertFalse(page.field_map_clear.isEnabled())
                    page._choose_field_map()
                    choose.assert_not_called()
                    # A queued dialog response may arrive after switching methods.
                    page.field_map_import_requested.emit("C1", "mock.csv", "measured", 1.0, 1)
                    page.field_map_clear_requested.emit("C1")
                    window._native_lens_field_provider.assert_not_called()
                    window._runtime_parameter_changed.assert_not_called()
                    self.assertEqual(window.state.simulation_mode, mode)
                    self.assertIn("C1", window.state.lens_field_map_descriptors)
            window._material_fields_active = False
            window._refresh_simulation_mode()
            self.assertTrue(page.field_map_import.isEnabled())
            self.assertTrue(page.field_map_clear.isEnabled())
            page.field_map_import.click()
            choose.assert_called_once()
            page.field_map_clear.click()
            self.assertNotIn("C1", window.state.lens_field_map_descriptors)
            window._runtime_parameter_changed.assert_called_once_with("lens_field_map")
        window._show_error.assert_not_called()
