"""Exact-launch preparation must track the same physical dependencies as the scalar solver."""
import unittest
from unittest.mock import patch

import numpy as np


class ExactPreparationTests(unittest.TestCase):
    def setUp(self):
        from temsim.column.state_layout import apply_physical_layout_to_state
        from temsim.editable_optics import select_optics_mode
        from temsim.optics.column import default_state
        from temsim.single_ray_segments import current, segment_session
        state = default_state()
        select_optics_mode(state, "coil")
        apply_physical_layout_to_state(state)
        self.state = state
        self.enterContext(patch("temsim.calculation_manifest.solver_source_identity",
                                return_value="coil-test"))
        self.enterContext(segment_session())
        current().snapshot_key = b"coil-test"

    def test_plan_reuse_revalidates_step_and_observation_planes(self):
        from temsim.physics.unified_field_particle import build_unified_plan

        def make(z):
            return build_unified_plan(self.state, 764.5, 765.5, checkpoint_z_mm=(z,))
        self.state.step_mm = .05
        original = make(765.)
        self.assertIs(original, make(765.))
        other = make(765.03)
        self.assertIsNot(original, other)
        self.assertIn(765.03, other.z_mm[other.checkpoint_index])
        self.state.step_mm = .025
        self.assertGreater(len(make(765.).z_mm), len(original.z_mm))

    def test_cached_provider_is_bound_to_actual_editor_settings(self):
        from temsim.physics.gun_field_environment import _magnetic_capture

        with patch("temsim.physics.instrument_magnetic.capture_instrument_magnetic_field",
                   side_effect=lambda _: object()) as capture:
            original = _magnetic_capture(self.state)
            self.assertIs(original, _magnetic_capture(self.state))
            self.state.electron_gun.emitter.emission_current_na *= .9
            self.assertIsNot(original, _magnetic_capture(self.state))
            self.assertEqual(capture.call_count, 2)

    def test_checkpoint_identity_matches_scalar_at_physical_boundaries(self):
        from temsim.physics.unified_field_runtime import get_unified_field_runtime
        from temsim.physics.unified_spatial_dependencies import (
            spatial_runtime_identities, spatial_runtime_identity,
        )

        runtime = get_unified_field_runtime(self.state)
        z = np.array([.45, .750, .7649, .765, .7651, 1.5992, 2.87415])
        upper = np.unique([z, np.nextafter(z, -np.inf), np.nextafter(z, np.inf)])
        boxes = np.array([[[-.0001, -.0002, .44], [.0002, .0003, v]] for v in upper])
        self.assertEqual(spatial_runtime_identities(runtime, boxes),
                         tuple(spatial_runtime_identity(runtime, b) for b in boxes))
        boxes[0, 1, 1] = np.nan
        with self.assertRaises(ValueError):
            spatial_runtime_identities(runtime, boxes)
