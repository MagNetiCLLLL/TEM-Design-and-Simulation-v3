"""Round-trip an edited column through all three real workbench selectors."""

from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from temsim.gui.joint_fem_page import JointFEMPage
from temsim.gui.main_window import MainWindow


class MethodSessionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def _window(self):
        tmp = Path(self.enterContext(TemporaryDirectory()))
        settings = QSettings(str(tmp / "main.ini"), QSettings.IniFormat)
        self.enterContext(patch("temsim.gui.main_window.QSettings", return_value=settings))
        self.enterContext(patch("temsim.gui.result_files.application_result_library_root", return_value=tmp))
        self.enterContext(patch.dict("os.environ", {"LOCALAPPDATA": str(tmp)}))
        self.enterContext(patch.object(MainWindow, "run_preview"))
        self.enterContext(patch.object(JointFEMPage, "start", autospec=True))
        error = self.enterContext(patch.object(MainWindow, "_show_error"))
        w = MainWindow()
        self.addCleanup(w.close)
        w.show()
        self.app.processEvents()
        return w, error

    def test_live_lens_sliders_edit_only_the_selected_drives_and_detach(self):
        from types import SimpleNamespace
        from PySide6.QtWidgets import QSlider
        from temsim.calculation_progress import CalculationProgress
        from temsim.editable_optics import set_coil_current, set_thin_lens
        from temsim.interactive_calculation import available_controls

        w, error = self._window()
        page = w.workspace.interactive_calculation
        events = []
        page.tuning_changed.connect(events.append)
        c2, p2 = "condenser_lens_2", "projector_lens_2"
        for method, next_method in (("thin", "coil"), ("coil", "hard_edge_lens_fem")):
            with self.subTest(method=method):
                w.set_simulation_mode(method)
                page.capture.click()
                group = method + "_lens"

                def drives(state):
                    return {c.key: c.current for c in available_controls(state) if c.group == group}

                initial = drives(w.state)
                ids = []
                for row, key in enumerate((c2, p2)):
                    control = next(c for c in page.controls if c.key == key and c.group == group)
                    page.choice.setCurrentIndex(page.controls.index(control))
                    page._add_range()
                    ids.append(control.identity)
                    for column, delta in ((1, -.001), (2, .001)):
                        page.ranges.cellWidget(row, column).setText(str(initial[key] + delta))
                page.live_start.click()
                self.assertTrue(page._live_mode, page.status.text())
                self.assertEqual(events[-1], ())
                self.assertEqual(drives(w.state), initial)
                page.show_live_progress(CalculationProgress("id", "Preview",
                    "Calibrating shared-potential scan response | 0/17 traces complete", 3, 100))
                self.assertIn("3.00%", page.live_status.text())
                page.display_tuning_status(SimpleNamespace(
                    simulation=SimpleNamespace(metrics={"particle_tuning": True, "section_gun_reused": True})))
                self.assertIn("gun reused", page.live_status.text())
                self.assertIn("last input to display", page.live_status.text())
                # An independent projection editor changes P2 after capture.
                p2_value = initial[p2] + .0003
                if method == "thin":
                    set_thin_lens(w.state, p2, field_t=p2_value)
                else:
                    set_coil_current(w.state, p2, p2_value)
                sliders = [page.live_widgets[i].parent().findChild(QSlider) for i in ids]
                sliders[0].setValue(9900)
                sliders[0].setValue(10000)
                sliders[0].sliderReleased.emit()
                self.assertEqual(len(events[-1]), 1)
                self.assertEqual(drives(w.state), {**initial, c2: initial[c2] + .001, p2: p2_value})
                sliders[1].setValue(0)
                sliders[1].sliderReleased.emit()
                saved = drives(w.state)
                self.assertEqual(saved, {**initial, c2: initial[c2] + .001, p2: initial[p2] - .001})
                sliders[0].setValue(200)
                self.assertTrue(page.timer.isActive())
                w._cancel_calculations()
                self.assertFalse(page.timer.isActive())
                self.assertEqual(drives(w.state), saved)
                self.assertEqual(sliders[0].value(), 10000)
                self.assertTrue(page._live_mode)
                sliders[0].setValue(100)
                self.assertTrue(page.timer.isActive())
                old_state = w.state
                w.set_simulation_mode(next_method)
                self.assertFalse(page.timer.isActive())
                self.assertFalse(page._live_mode)
                self.assertFalse(page.live_widgets)
                self.assertIsNone(page.source_state)
                self.assertEqual(page.ranges.rowCount(), 0)
                self.assertEqual(drives(old_state), saved)
        error.assert_not_called()

    def test_live_archive_coalesces_and_excludes_superseded_frames(self):
        w, _ = self._window()
        old, new = object(), object()
        with patch.object(w, "_archive_matching_particle_result") as save, patch.object(
                w.workspace, "_last_result", new):
            w._queue_live_archive(old)
            w._flush_live_archive()
            save.assert_not_called()
            w._queue_live_archive(old)
            w._queue_live_archive(new)
            self.assertTrue(w._live_archive_timer.isActive())
            w._flush_live_archive()
            w._flush_live_archive()
            save.assert_called_once_with(new)
            w._queue_live_archive(new)
            w._cancel_calculations()
            w._flush_live_archive()
            save.assert_called_once_with(new)

    def test_background_preset_does_not_reassemble_the_other_side(self):
        from temsim.assembly.catalog import AssemblyCatalog
        from temsim.editable_optics import set_thin_lens
        from temsim.gui.operating_preset_controller import OperatingPresetController
        from tools.validate_thin_normal import thin_normal_state
        state = thin_normal_state(1024)
        controller = OperatingPresetController()
        catalog = AssemblyCatalog()
        selection = catalog.default_selection()
        outputs, errors = [], []
        controller.result_ready.connect(lambda candidate, *_: outputs.append(candidate))
        controller.failed.connect(errors.append)
        with patch.object(controller.pool, "start", side_effect=lambda worker: worker.run()), patch(
            "temsim.gui.operating_preset_controller.apply_physical_layout_to_state"
        ) as reassemble:
            set_thin_lens(state, "projector_lens_1", field_t=.031)
            controller.submit(state, catalog, selection, "micro_probe", None)
            self.assertFalse(errors, errors)
            candidate = outputs.pop()
            self.assertEqual(candidate.illumination_mode, "TEM")
            self.assertEqual(candidate.thin_lens_planes["projector_lens_1"]["field_t"], .031)
            set_thin_lens(candidate, "condenser_lens_2", field_t=.027)
            controller.submit(candidate, catalog, selection, None, "imaging", focus_at_receiver=True)
            self.assertFalse(errors, errors)
            focused = outputs.pop()
            self.assertEqual(focused.projector_mode, "image")
            self.assertEqual(focused.thin_lens_planes["condenser_lens_2"]["field_t"], .027)
            self.assertEqual((state.illumination_mode, state.projector_mode), ("STEM", "diffraction"))
            reassemble.assert_not_called()

    def test_illumination_and_projection_are_separate_panel_actions(self):
        from temsim.editable_optics import lens_controls, set_coil_current, set_thin_lens
        from temsim.editor_illumination import working_points
        w, error = self._window()
        panel = w.assembly_panel
        c2, p2 = "condenser_lens_2", "projector_lens_2"
        for method in ("thin", "coil"):
            with self.subTest(method=method):
                w.set_simulation_mode(method)
                state = w.state
                state.camera.inserted = True
                state.descan_deflector.scan_enabled = True
                state.stem_detectors[0].readout_enabled = False

                def edit(key):
                    if method == "thin":
                        set_thin_lens(state, key, field_t=.034)
                    else:
                        set_coil_current(state, key, -.32)
                    return lens_controls(state, key)

                points = working_points("ideal_" + method)
                drive = "field_t" if method == "thin" else "current_a"
                self.assertEqual(lens_controls(state, c2)[drive], points["nano_probe"][c2])
                # Stage two choices. Applying illumination leaves the projection
                # pending and preserves the hand-adjusted outgoing drive.
                projection = edit(p2)
                panel.probe_mode.setCurrentIndex(panel.probe_mode.findData("micro_probe"))
                panel.projector_mode.setCurrentIndex(panel.projector_mode.findData("imaging"))
                panel.apply_condenser_button.click()
                self.assertEqual((state.illumination_mode, state.projector_mode), ("TEM", "diffraction"))
                self.assertEqual(lens_controls(state, p2), projection)
                self.assertEqual(lens_controls(state, c2)[drive], points["micro_probe"][c2])
                self.assertEqual(panel.projector_mode.currentData(), "imaging")
                self.assertTrue(panel.direct_alignment_panel.beam_alignment_editor.isEnabled())
                # Reapplying Image cannot reload a stored illumination point.
                illumination = edit(c2)
                state.condenser_aperture_2.radius_mm = .037
                for _ in range(2):
                    panel.apply_projector_button.click()
                    self.assertEqual((state.illumination_mode, state.projector_mode), ("TEM", "image"))
                    self.assertEqual(lens_controls(state, c2), illumination)
                    self.assertEqual(state.condenser_aperture_2.radius_mm, .037)
                if method == "coil":
                    from temsim.coil_projector import working_points as relay_points
                    self.assertEqual(lens_controls(state, p2)[drive], relay_points()["imaging"][p2])
                    self.assertEqual(lens_controls(state, "objective_lens")[drive],
                                     relay_points()["objective"]["objective_lens"])
                # A legacy paired callback with unchanged selections is a no-op.
                w.apply_operating_modes("micro_probe", "imaging")
                self.assertEqual(lens_controls(state, c2), illumination)
                self.assertEqual(state.condenser_aperture_2.radius_mm, .037)
                panel.probe_mode.setCurrentIndex(panel.probe_mode.findData("nano_probe"))
                self.assertEqual(panel.focus_image_button.isEnabled(), method == "thin")
                panel.projector_mode.setCurrentIndex(panel.projector_mode.findData("diffraction"))
                panel.apply_projector_button.click()
                self.assertEqual((state.illumination_mode, state.projector_mode), ("TEM", "diffraction"))
                self.assertEqual(panel.selected_condenser_mode_key(), "nano_probe")
                self.assertEqual(lens_controls(state, c2), illumination)
                if method == "coil":
                    self.assertEqual(lens_controls(state, p2), projection)
                projection = edit(p2)
                panel.apply_condenser_button.click()
                self.assertEqual((state.illumination_mode, state.projector_mode), ("STEM", "diffraction"))
                self.assertEqual(lens_controls(state, p2), projection)
                self.assertTrue(state.camera.inserted)
                self.assertTrue(state.descan_deflector.scan_enabled)
                self.assertFalse(state.stem_detectors[0].readout_enabled)
                self.assertEqual(lens_controls(state, c2)[drive], points["nano_probe"][c2])
                panel.probe_mode.setCurrentIndex(panel.probe_mode.findData("micro_probe"))
                panel.apply_condenser_button.click()
                self.assertEqual(lens_controls(state, c2), illumination)
                self.assertEqual(lens_controls(state, p2), projection)
                error.assert_not_called()

    def test_method_settings_and_receiver_are_independent(self):
        w, error = self._window()
        assembly, thin = w.assembly, w.state
        thin.condenser_aperture_2.radius_mm = .037
        menu = w.assembly_panel.thin_receiver
        self.assertFalse(menu.isHidden())
        actions = {a.data(): a for a in menu.menu().actions()}
        self.assertEqual(len(actions), 5)
        self.assertFalse(thin.camera.inserted)
        self.assertTrue(all(d.inserted for d in thin.stem_detectors))
        self.assertFalse(thin.descan_deflector.scan_enabled)
        thin.descan_deflector.scan_enabled = True
        thin.stem_detectors[0].readout_enabled = False
        selector = w.assembly_panel.projector_mode
        selector.setCurrentIndex(selector.findData("imaging"))
        self.assertTrue(w.assembly_panel.apply_projector_button.isEnabled())
        actions["camera_imaging"].trigger()
        self.assertTrue(w.assembly_panel.apply_condenser_button.isEnabled())
        self.assertFalse(thin.camera.inserted)
        self.assertTrue(thin.descan_deflector.scan_enabled)
        self.assertFalse(thin.stem_detectors[0].readout_enabled)
        self.assertEqual(w.assembly_panel.projector_mode.currentData(), "imaging")
        thin.camera.inserted = True
        actions["stem_diffraction"].trigger()
        self.assertTrue(thin.camera.inserted)
        self.assertTrue(all(d.inserted for d in thin.stem_detectors))
        self.assertTrue(thin.descan_deflector.scan_enabled)
        self.assertFalse(thin.stem_detectors[0].readout_enabled)
        self.assertEqual(thin.condenser_aperture_2.radius_mm, .037)
        thin.electron_gun.emitter.ray_count = 3200
        thin.electron_gun.electrostatic_lens.voltage_kv = .16
        thin.step_mm = .09
        thin.camera.inserted = True
        thin.projector_mode = "image"
        thin.nanoprobe_range = "large_angle"
        thin.lenses[0].enabled = False
        w.set_simulation_mode("coil")
        error.assert_not_called()
        coil = w.state
        self.assertTrue(menu.isHidden())
        self.assertEqual(w.assembly, assembly)
        self.assertIsNot(coil, thin)
        self.assertIsNot(coil.electron_gun, thin.electron_gun)
        self.assertEqual(w.workspace.illumination_bar.method.currentData(), "coil")
        self.assertAlmostEqual(coil.condenser_aperture_2.radius_mm, .05)
        self.assertNotEqual(coil.electron_gun.emitter.ray_count, 3200)
        self.assertNotEqual(coil.electron_gun.electrostatic_lens.voltage_kv, .16)
        self.assertEqual(coil.nanoprobe_range, "normal")
        self.assertEqual(coil.projector_mode, "diffraction")
        self.assertFalse(coil.camera.inserted)
        self.assertTrue(coil.lenses[0].enabled)
        self.assertEqual(coil.step_mm, .05)
        self.assertFalse(coil.thin_lens_planes)
        coil.condenser_aperture_2.radius_mm = .043
        coil.electron_gun.emitter.ray_count = 3800
        coil.electron_gun.electrostatic_lens.voltage_kv = .23
        w.set_simulation_mode("hard_edge_lens_fem")
        self.assertTrue(w.assembly_panel.setup_scroll_area.isHidden())
        self.assertTrue(w.parameter_panel.isHidden())
        self.assertTrue(w.assembly_panel.component_pages.isTabVisible(1))
        self.assertTrue(w.assembly_panel.component_pages.isTabVisible(w.assembly_panel.assembly_tree_index))
        self.assertFalse(w.assembly_panel.component_pages.isTabVisible(0))
        self.assertEqual(w.fem_page.projector.mode.currentData(), ("diffraction", "flu_screen"))
        self.assertIs(w.live_tuning_pages.currentWidget(), w.fem_live_tuning)
        self.assertFalse(w.workspace.interactive_calculation.isEnabled())
        self.assertTrue(w.fem_page.live_tuning_toggle.isEnabled())
        self.assertIs(w.fem_page.live_tuning_toggle.defaultAction(), w.live_tuning_dock.toggleViewAction())
        w.fem_page.projector.scale.setValue(85.)
        w.set_simulation_mode("thin")
        error.assert_not_called()
        self.assertIs(w.state, thin)
        self.assertIs(w.live_tuning_pages.currentWidget(), w.workspace.interactive_calculation)
        self.assertTrue(w.workspace.interactive_calculation.isEnabled())
        self.assertTrue(w.state.camera.inserted)
        self.assertEqual(w.state.step_mm, .09)
        self.assertEqual(w.state.projector_mode, "image")
        self.assertEqual(w.state.nanoprobe_range, "large_angle")
        self.assertEqual(w.state.condenser_aperture_2.radius_mm, .037)
        self.assertEqual(w.state.electron_gun.emitter.ray_count, 3200)
        self.assertEqual(w.state.electron_gun.electrostatic_lens.voltage_kv, .16)
        self.assertFalse(w.state.lenses[0].enabled)
        self.assertFalse(w.assembly_panel.setup_scroll_area.isHidden())
        self.assertFalse(w.parameter_panel.isHidden())
        w.set_simulation_mode("coil")
        self.assertIs(w.state, coil)
        self.assertEqual(w.state.condenser_aperture_2.radius_mm, .043)
        self.assertEqual(w.state.electron_gun.emitter.ray_count, 3800)
        self.assertEqual(w.state.electron_gun.electrostatic_lens.voltage_kv, .23)
        # An edit to the same mechanical modules invalidates the cached
        # geometry. It must not replace the thin controls with coil values.
        thin._resolved_assembly = replace(assembly, exit_z_mm=assembly.exit_z_mm + 1.)
        w.set_simulation_mode("thin")
        error.assert_not_called()
        self.assertEqual(w.assembly, assembly)
        self.assertIsNot(w.state, thin)
        self.assertEqual(w.state.condenser_aperture_2.radius_mm, .037)
        self.assertEqual(w.state.electron_gun.emitter.ray_count, 3200)
        self.assertEqual(w.state.electron_gun.electrostatic_lens.voltage_kv, .16)
        w.set_simulation_mode("hard_edge_lens_fem")
        self.assertEqual(w.fem_page.projector.scale.value(), 85.)
        self.assertEqual(w.assembly, assembly)
        error.assert_not_called()
