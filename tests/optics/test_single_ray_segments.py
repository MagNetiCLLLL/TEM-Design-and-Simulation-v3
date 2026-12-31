"""A restart requires an exact launch and a matching physical prefix."""
import unittest
from unittest.mock import patch

import numpy as np

from temsim import editor_single_ray as single
from temsim import single_ray_segments
from temsim.column.state_layout import apply_physical_layout_to_state
from temsim.editable_optics import lens_controls, select_optics_mode, set_coil_current, set_thin_lens
from temsim.optics.column import default_state
from tests.optics.test_editor_single_ray import LAUNCH, _axial_gun


class EditorSegmentTests(unittest.TestCase):
    @patch("temsim.editor_single_ray._gun_trace", side_effect=_axial_gun)
    def test_thin_resume_reclips_receiver_and_c2_and_recomputes_changed_action(self, gun):
        state = default_state()
        select_optics_mode(state, "thin")
        for plane in state.recording_planes:
            plane.inserted = plane is state.camera
        with single_ray_segments.segment_session():
            original, first = single.trace_editor(state, LAUNCH)
            self.assertEqual(first["reused_segments"], [])
            state.fluorescent_screen.inserted = True
            path, screen = single.trace_editor(state, LAUNCH)
            self.assertEqual(screen["component"], state.fluorescent_screen.key)
            self.assertLess(path[-1, 2], original[-1, 2])
            self.assertIn("gun", screen["reused_segments"])
            self.assertIn("illumination", screen["reused_segments"])
            state.fluorescent_screen.inserted = False
            key = "projector_lens_2"
            set_thin_lens(state, key, field_t=.99*lens_controls(state, key)["field_t"])
            changed, status = single.trace_editor(state, LAUNCH)
            self.assertEqual(status["reused_segments"], ["gun", "illumination"])
            z = first["specimen_z_mm"]
            np.testing.assert_array_equal(original[original[:, 2] <= z], changed[changed[:, 2] <= z])
            self.assertFalse(np.array_equal(original[-1], changed[-1]))
            with single_ray_segments.segment_session():
                fresh, meta = single.trace_editor(state, LAUNCH)
                self.assertEqual(meta["reused_segments"], [])
                np.testing.assert_array_equal(fresh, changed)
            aperture = state.condenser_aperture_2
            aperture.enabled = True
            aperture.offset_x_mm = 1.
            _, status = single.trace_editor(state, LAUNCH)
            self.assertEqual(status["component"], aperture.key)
            self.assertFalse(status["sample_reached"])
            self.assertEqual(gun.call_count, 2)
            _, changed = single.trace_editor(state, dict(LAUNCH, energy_ev=.321))
            self.assertEqual(changed["reused_segments"], [])
            self.assertEqual(gun.call_count, 3)
        self.assertIsNone(single_ray_segments.current())

    @patch("temsim.editor_single_ray._gun_trace", side_effect=_axial_gun)
    def test_copper_tail_and_emission_time_invalidate_the_gun(self, gun):
        state = default_state()
        select_optics_mode(state, "coil")
        apply_physical_layout_to_state(state)
        with single_ray_segments.segment_session():
            def reuse():
                meta = dict(method="coil", reused_segments=[])
                single._gun_segment(state, LAUNCH, single_ray_segments.current(), meta)
                return meta["reused_segments"]

            self.assertEqual(reuse(), [])
            self.assertEqual(reuse(), ["gun"])
            state.simulation_time_s = 1.e-6
            self.assertEqual(reuse(), [])
            key = "projector_lens_2"
            set_coil_current(state, key, lens_controls(state, key)["current_a"]+.05)
            apply_physical_layout_to_state(state)
            self.assertEqual(reuse(), [])
            self.assertEqual(gun.call_count, 3)
