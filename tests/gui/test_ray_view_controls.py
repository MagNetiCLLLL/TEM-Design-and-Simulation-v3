"""Independent optical results use the same diagram and plane navigation."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.gui.diagnostic_tabs import TransverseBeamView
from temsim.gui.joint_fem_page import JointFEMPage
from temsim.gui.ray_display_sample import select_paths
from temsim.gui.ray_view_controls import RayPlaneNavigation, RayViewBar, fit_ray_plot
from temsim.gui.visualization import VisualizationWorkspace


def _branch(ids, z, stops):
    return SimpleNamespace(
        source_ray_id=np.asarray(ids), source_azimuth_rad=np.zeros(len(ids)),
        z=np.asarray(z, float), x=np.zeros((len(z), len(ids))),
        blocked_z=np.asarray(stops, float), alive=np.isnan(stops), ray_weight=np.ones(len(ids)))


class RepresentativePathsTests(unittest.TestCase):
    def test_all_stopped_paths_remain_visible_without_inventing_exits(self):
        ids = np.arange(1024)
        stops = np.full(len(ids), 765.)
        incident = _branch(ids, [0., 1600.], stops)
        post = _branch(ids, [1600., 3000.], stops)
        chosen, count = select_paths(SimpleNamespace(incident=incident), (incident, post), 48, True, 2800.)
        self.assertEqual(count, 0)
        self.assertEqual(len(chosen[id(incident)]), 48)
        self.assertEqual(len(chosen[id(post)]), 0)

    def test_rare_arrivals_have_display_slots_and_match_reordered_exits(self):
        ids = np.arange(1024) + 500
        stops = np.full(len(ids), 765.)
        stops[[2, 17]] = np.nan
        incident = _branch(ids, [0., 1600.], stops)
        # A zero-current probe is not a physical arrival.
        incident.alive[4] = True
        incident.blocked_z[4] = np.nan
        incident.ray_weight[4] = 0.
        detector = _branch([517, 502, 514], [1600., 3000.], [2800., 2000., 765.])
        simulation = SimpleNamespace(incident=incident)
        for arrivals_only in (False, True):
            chosen, count = select_paths(simulation, (incident, detector), 48, arrivals_only, 2800.)
            self.assertEqual(count, 2)
            self.assertEqual(len(chosen[id(incident)]), 2 if arrivals_only else 48)
            self.assertTrue(set((2, 17)).issubset(chosen[id(incident)]))
            np.testing.assert_array_equal(chosen[id(detector)], [0, 1])
            np.testing.assert_array_equal(incident.blocked_z[[1, 3, 5]], [765., 765., 765.])

    def test_one_receiver_hit_cannot_disappear_among_many_arrivals(self):
        ids = np.arange(1024)
        incident = _branch(ids, [0., 1600.], np.full(len(ids), np.nan))
        stops = np.full(len(ids), 2000.)
        stops[7] = 2800.
        detector = _branch(ids[::-1], [1600., 3000.], stops)
        simulation = SimpleNamespace(incident=incident)
        chosen, count = select_paths(simulation, (incident, detector), 48, True, 2800.)
        self.assertEqual(count, len(ids))
        self.assertIn(7, chosen[id(detector)])
        self.assertIn(ids[::-1][7], chosen[id(incident)])
        np.testing.assert_array_equal(chosen[id(incident)], np.sort(ids[::-1][chosen[id(detector)]]))


class RayViewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def test_first_position_fit_frames_an_offset_probe_and_respects_manual_zoom(self):
        panel = TransverseBeamView()
        self.addCleanup(panel.close)
        panel.resize(530, 980)
        panel.show()
        self.app.processEvents()
        self.assertEqual(panel.plot.size(), panel.source_plot.plot.size())
        self.assertLess(2 * panel.plot.height(), panel.height())
        panel._fit_coordinates = (np.array([-.00067, -.00061]), np.array([-.00068, -.00060]))
        panel._fit_beam_view()
        fitted = np.asarray(panel.plot.viewRange())
        np.testing.assert_allclose(fitted.mean(axis=1), [-.00064, -.00064])
        self.assertTrue(np.all(fitted[:, 1] < 0.))
        panel.plot.setRange(xRange=(-.00061, -.00060), yRange=(-.00069, -.00067), padding=0.)
        panel._manual_view_range_changed(None)
        before = np.asarray(panel.plot.viewRange())
        panel.set_projection_angle(65.1)
        panel._restore_centered_view_ranges()
        self.app.processEvents()
        np.testing.assert_allclose(panel.plot.viewRange(), before)
        panel.set_plot_size_state({"beam": [525, 350], "legend": [175, 175]})
        self.assertEqual(panel.plot.width(), 525)
        self.assertFalse(panel.plot_size_state()["fit_panel"])
        panel.display_result(None)
        self.assertFalse(panel._view_scale_initialized)

    def test_projection_change_refits_only_an_automatic_xy_view(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        panel = TransverseBeamView()
        self.addCleanup(panel.close)
        def result(mode):
            return SimpleNamespace(state_snapshot=SimpleNamespace(projector_mode=mode))
        with patch.object(panel, "_redraw"):
            panel.display_result(result("image"), focus=("z", 2986.65))
            panel._view_scale_initialized = True
            panel.display_result(result("image"))
            self.assertTrue(panel._view_scale_initialized)
            panel.display_result(result("diffraction"))
            self.assertFalse(panel._view_scale_initialized)
            panel._view_scale_initialized = panel._manual_position_view = True
            panel.display_result(result("image"))
            self.assertTrue(panel._view_scale_initialized)

    def test_shared_view_controls_use_their_own_results(self):
        editor, fem = VisualizationWorkspace(), JointFEMPage()
        self.addCleanup(editor.close)
        self.addCleanup(fem.close)
        for page, tabs in ((editor, editor.ray_beam_tabs), (fem, fem.beam_panel.tabs)):
            self.assertIsInstance(page.navigation, RayPlaneNavigation)
            self.assertIsInstance(page.view_controls_scroll, RayViewBar)
            self.assertEqual([tabs.tabText(i) for i in range(2)], ["Position X-Y", "Beam observation"])
            self.assertFalse(page.navigation.isEnabled())
            # A retracted receiver wall can be wider than the ray envelope.
            # It must not compress the fitted rays or crop the full Z range.
            page.plot.plot([0, 3000], [-150, 150])
            ray = page.plot.plot([0, 765], [-.05, .05])
            self.assertTrue(fit_ray_plot(page.plot, [ray], extent=(0., 3000.)))
            (left, right), (bottom, top) = page.plot.viewRange()
            self.assertLessEqual(left, 0.)
            self.assertGreaterEqual(right, 3000.)
            self.assertLess(top - bottom, 1.)
        incident = _branch([2, 3], [0., 1600.], [np.nan, 765.])
        post = _branch([2, 3], [1600., 3000.], [2800., 765.])
        metrics = {"section_full_path": True, "section_component_keys": ()}
        simulation = SimpleNamespace(incident=incident, branches={"post": post}, metrics=metrics)
        screen = SimpleNamespace(name="Screen", z_mm=2800., inserted=True)
        inactive = SimpleNamespace(name="Unused", z_mm=1800., inserted=False)
        state = SimpleNamespace(recording_planes=(inactive, screen))
        editor._last_result = result = SimpleNamespace(simulation=simulation, state_snapshot=state)
        editor._prepare_ray_view(result, (incident, post))
        self.assertEqual(editor.preferred_observation_z(3000.), 1600.)
        self.assertEqual(editor.preferred_observation_z(900.), 900.)
        self.assertFalse(fem.navigation.isEnabled())
        with patch.object(editor, "jump_to_ray_position") as jump:
            for button, z in ((editor.navigation.tip, 0.), (editor.navigation.specimen, 1600.),
                              (editor.navigation.receiver, 2800.)):
                button.click()
                jump.assert_called_with(z)
            editor.navigation.z_spin.setRange(0., 3000.)
            editor.navigation.z_spin.setValue(765.)
            jump.assert_called_with(765.)
            editor.navigation.go.click()
            jump.assert_called_with(765.)
        metrics.update(section_full_path=False, section_component_keys=("P1",))
        self.assertEqual(editor.preferred_observation_z(2450.), 2450.)
        metrics.update(section_sample_reference_reached=False)
        editor._prepare_ray_view(result, (incident,))
        self.assertFalse(editor.navigation.specimen.isEnabled())
        self.assertFalse(editor.navigation.receiver.isEnabled())
        self.assertFalse(editor.arrivals.isEnabled())
