"""Real FEM dock controls with controllable asynchronous worker completions."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QEvent
from PySide6.QtWidgets import QApplication

from temsim.fem import normal_default as normal
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui.fem_live_tuning import FEMLiveTuning
from temsim.gui.joint_fem_page import JointFEMPage
from tests.fem.test_normal_default import make_trace


C1 = "Illumination", "C1"
C2 = "Illumination", "C2"
P2 = "Projection", "P2"


class FEMLiveTuningTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.manifest = default_fem_profile()
        cls.profile = load_profile(cls.manifest)

    def setUp(self):
        self.page = p = JointFEMPage()
        self.live = t = FEMLiveTuning(p)
        self.addCleanup(self._dispose)
        p._active = True
        p.total_field_manifest, p.profile = self.manifest, self.profile
        p.projector.mode.setCurrentIndex(3)
        folder = Path(self.enterContext(TemporaryDirectory()))
        make_trace(folder, p.profile, dual_gap=True)
        p._show_illumination(folder, normal.MODE, normal.dual_gap_options())
        p._set_job_controls(True)
        self.app.processEvents()
        self.launch = self.enterContext(patch.object(p, "_run_illumination"))
        self.downstream = self.enterContext(patch("temsim.gui.fem_live_tuning.apply_live_projector"))
        t.capture.click()
        self.assertIn(C2, t.captured)

    def _dispose(self):
        self.page.shutdown()
        for widget in (self.live, self.page):
            widget.close()
            widget.deleteLater()
            self.app.sendPostedEvents(widget, QEvent.Type.DeferredDelete)

    def choose(self, *keys):
        t = self.live
        for key in keys:
            i = next(i for i in range(t.choice.count()) if t.choice.itemData(i) == key)
            t.choice.setCurrentIndex(i)
            t.add.click()
        t.live_start.click()
        self.assertTrue(t.armed, t.status.text())
        self.launch.assert_not_called()
        self.downstream.assert_not_called()

    def test_pause_with_multiple_handles_down_waits_for_final_release(self):
        self.choose(C1, C2)
        live = self.live
        for key in (C1, C2):
            live.rows[key].slider.setSliderDown(True)
            live.rows[key].slider.setValue(5090)
        live._submit()
        self.launch.assert_not_called()
        live.rows[C1].slider.setSliderDown(False)
        self.launch.assert_not_called()
        live.rows[C2].slider.setValue(5110)
        live.rows[C2].slider.setSliderDown(False)
        self.launch.assert_called_once()
        self.assertEqual(live.running, {key: live.rows[key].value.value() for key in (C1, C2)})

    def test_release_after_pause_allows_inflight_plot_to_finish(self):
        self.choose(C2)
        t = self.live
        slider = t.rows[C2].slider
        slider.setSliderDown(True)
        slider.setValue(5090)
        t._submit()
        self.assertFalse(t.timer.isActive())
        t.preview.busy = True
        with patch.object(t.preview, "release"):
            slider.setSliderDown(False)
        self.launch.assert_not_called()
        self.assertTrue(t.timer.isActive())
        t.timer.timeout.emit()
        self.launch.assert_called_once()

    def test_slider_release_retraces_only_edited_lens_and_coalesces_next_frame(self):
        self.choose(C1, C2)
        p, t = self.page, self.live
        slider = t.rows[C2].slider
        for i in range(5050, 5080):
            slider.setValue(i)
        self.launch.assert_not_called()
        slider.sliderReleased.emit()
        value = t.rows[C2].value.value()
        self.assertEqual(t.running, {C2: value})
        mode, args = self.launch.call_args.args
        self.assertEqual(mode, normal.MODE)
        self.assertEqual([args[i+1] for i,x in enumerate(args) if x=="--current"], [f"C2={value}"])
        self.assertEqual(args[args.index("--count")+1], str(normal.COUNT))
        for i in range(5090, 5100):
            slider.setValue(i)
            slider.sliderReleased.emit()
        self.launch.assert_called_once()
        last = t.rows[C2].value.value()
        self.assertEqual(t.pending, {C2: last})
        # Completion acknowledges the first setting only. The queued command
        # must be based on the newly accepted beam and keep the new slider value.
        with patch.object(t, "_currents", return_value={**t.captured, C2: value}):
            p.job_state_changed.emit()
            self.app.processEvents()
        self.assertEqual(self.launch.call_count, 2)
        self.assertEqual(t.running, {C2: last})
        self.assertEqual(t.rows[C2].value.value(), last)
        self.assertFalse(t.pending)

    def test_release_prioritizes_inflight_paths_but_keeps_the_full_trial_deadline(self):
        self.choose(C2)
        t = self.live
        slider = t.rows[C2].slider
        slider.setSliderDown(True)
        slider.setValue(5080)
        t.preview.busy = True
        with patch.object(t.preview, "release") as release:
            slider.setSliderDown(False)
            release.assert_called_once()
        self.assertTrue(t.timer.isActive())
        self.launch.assert_not_called()
        # Missing or intercepted preview IDs may never supply a packet.
        t.timer.timeout.emit()
        self.launch.assert_called_once()
        self.assertEqual(t.running, {C2: t.rows[C2].value.value()})

    def test_inflight_paths_are_labelled_only_during_continuous_drag(self):
        self.choose(C2)
        p, t = self.page, self.live
        slider = t.rows[C2].slider
        slider.setSliderDown(True)
        slider.setValue(5080)
        earlier = {C2: t.rows[C2].value.value()}
        slider.setValue(5084)
        requested = t.pending.copy()
        t.preview.tracking.emit((p.ray_paths, None), earlier)
        self.assertIn(f"C2 {earlier[C2]:+.12g} A", t.context.text())
        self.assertTrue(p._preview)
        self.assertIsNone(t._latest_paths)
        self.assertIsNone(t.preview_seconds)
        self.assertEqual(t.pending, requested)
        slider.setSliderDown(False)
        self.assertEqual(t.running, requested)
        with patch.object(p, "_draw_rays") as draw:
            t.preview.tracking.emit((p.ray_paths, None), earlier)
            draw.assert_not_called()
        self.launch.assert_called_once()

    def test_return_before_submission_discards_preview_and_restores_zoom(self):
        p, t = self.page, self.live
        self.choose(C2)
        slider = t.rows[C2].slider
        p.plot.setRange(xRange=(570., 651.), yRange=(-.3, .3), padding=0)
        view = p.plot.viewRange()
        slider.setValue(5080)
        # A matched packet can arrive during a drag before the full trial starts.
        t._preview((p.ray_paths, None))
        self.assertTrue(p._preview)
        self.assertTrue(p.probe_details.isHidden())
        self.assertFalse(p.beam_panel.isEnabled())
        slider.setValue(t.rows[C2]._origin_tick)
        slider.sliderReleased.emit()
        self.app.processEvents()
        self.assertIsNone(p._preview)
        self.assertIsNone(t._latest_paths)
        self.assertEqual(p.plot.viewRange(), view)
        self.assertFalse(p.probe_details.isHidden())
        self.assertTrue(p.beam_panel.isEnabled())
        self.launch.assert_not_called()

    def test_projection_waits_for_new_beam_and_does_not_retrace_illumination(self):
        p, t = self.page, self.live
        measured = {**t.captured, P2: -2.}
        with patch.object(t, "_currents", return_value=measured):
            t.capture.click()
            self.choose(C1, P2)
            self.assertTrue(t.rows[P2].limits.isHidden())
            self.assertIn("Range", t.rows[P2].span_label.text())
            p.plot.setRange(xRange=(500., 730.), yRange=(-.2, .2), padding=0)
            p.beam_panel.select_z(600.)
            t.rows[P2].value.setValue(-2.001)
            t.rows[C1].slider.setValue(5100)
            t.rows[C1].slider.sliderReleased.emit()
            self.launch.assert_called_once()
            self.downstream.assert_not_called()
            measured[C1] = t.rows[C1].value.value()
            p.plot.setRange(xRange=(0., 1500.), yRange=(-5., 5.), padding=0)
            p.beam_panel.select_z(1000.)
            t._refresh()
            self.assertEqual(p.plot.viewRange(), [[500., 730.], [-.2, .2]])
            self.assertEqual(p.beam_panel.z_spin.value(), 600.)
            self.downstream.assert_called_once_with(p.projector, {"P2": -2.001})
            measured[P2] = -2.001
            p.projector.job_finished.emit(True)
            self.app.processEvents()
            self.assertFalse(t.running)
            self.launch.assert_called_once()
            self.assertIn("updated", t.status.text())

    def test_cancel_and_method_exit_discard_delayed_writes(self):
        self.choose(C2)
        t = self.live
        t.rows[C2].slider.setValue(5080)
        self.assertTrue(t.timer.isActive())
        t.stop.click()
        self.assertFalse(t.timer.isActive())
        self.assertFalse(t.rows)
        self.launch.assert_not_called()
        t.capture.click()
        self.choose(C1)
        t.rows[C1].slider.setValue(5250)
        self.assertTrue(self.page.shutdown())
        self.assertFalse(t.pending or t.running or t.armed or t.captured)
        t._submit()
        self.launch.assert_not_called()

    def test_reject_changed_reference_and_failed_drive_without_replaying_queue(self):
        t = self.live
        self.choose(C2)
        t.rows[C2].slider.setValue(5070)
        t.rows[C2].slider.sliderReleased.emit()
        t.rows[C2].slider.setValue(5080)
        self.page._set_status("Illumination trial failed.")
        self.page.job_state_changed.emit()
        self.app.processEvents()
        self.assertFalse(t.pending or t.running or t.armed)
        self.assertIn("failed", t.status.text())
        self.launch.assert_called_once()
        t.capture.click()
        self.page._geometry_saved()
        self.assertFalse(t.armed or t.captured or t.capture.isEnabled())
