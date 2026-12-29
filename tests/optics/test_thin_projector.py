"""Thin Normal projector checks using the live column, without firing the gun."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.operating_modes import apply_operating_mode_pair, apply_projector_mode
from temsim.optics.direct_alignment import diffraction_reference_plane, diffraction_transfers
from temsim.physics.column_wall import active_column_bores
from temsim.physics.thin_optics import capture_thin_actions
from temsim.physics.thin_projection import trace_postspecimen
from temsim.thin_projector import apply_thin_projector
from tools.validate_thin_normal import thin_normal_state


def _round_trip(state):
    return type(state).from_dict(json.loads(json.dumps(state.to_dict())),
                                 resolved_assembly=state._resolved_assembly)


def _fixed_inputs(state):
    data = state.to_dict()
    incident = tuple(a for a in capture_thin_actions(state) if a.z_mm <= state.sample.z_mm)
    return (incident, data["electron_gun"], data["sample"], data["apertures"],
            data["component_placements"], active_column_bores(state),
            [(lens.key, lens.z_mm) for lens in state.lenses],
            [(p.key, p.z_mm, p.outer_width_mm, p.inner_diameter_mm) for p in state.recording_planes])


class ThinProjectorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.normal = thin_normal_state(1024)

    def setUp(self):
        self.state = _round_trip(self.normal)

    def test_camera_and_screen_images_have_four_real_intermediate_images(self):
        state = self.state
        for receiver in (state.camera, state.fluorescent_screen):
            with self.subTest(receiver=receiver.key):
                apply_thin_projector(state, "camera_imaging" if receiver is state.camera else "screen_imaging")
                # Use the executed angular blocks just after each action. Between
                # actions B(z + dz) = B(z) + dz D(z), even for a rotated image.
                planes = sorted({a.z_mm for a in capture_thin_actions(state)
                                 if state.sample.z_mm < a.z_mm < receiver.z_mm} | {receiver.z_mm})
                maps = diffraction_transfers(state, planes)
                target = maps[receiver.z_mm]
                np.testing.assert_allclose(np.linalg.svd(target.j_img, compute_uv=False), 100_000., rtol=1e-8)
                np.testing.assert_allclose(target.j_diff_m_per_rad, 0., atol=1e-10)
                np.testing.assert_allclose(target.position_offset_m, 0., atol=1e-12)
                images = []
                for z, end in zip(planes, planes[1:]):
                    b, d = maps[z].j_diff_m_per_rad, maps[z].k_diff
                    dz_m = -np.sum(b * d) / np.sum(d * d)
                    focus = z + 1000. * dz_m
                    if z < focus <= end and focus < receiver.z_mm - 1e-4:
                        np.testing.assert_allclose(b + dz_m * d, 0., atol=1e-10)
                        images.append(focus)
                self.assertEqual(len(images), 4, images)

    def test_diffraction_length_is_50_mm_at_the_designated_reference(self):
        state = self.state
        for preset, receiver in (("stem_diffraction", state.fluorescent_screen),
                                 ("screen_diffraction", state.fluorescent_screen),
                                 ("camera_diffraction", state.camera)):
            with self.subTest(preset=preset):
                apply_thin_projector(state, preset)
                targets = [receiver.z_mm]
                if preset == "stem_diffraction":
                    targets.extend(p.z_mm for p in state.stem_detectors)
                maps = diffraction_transfers(state, targets)
                np.testing.assert_allclose(maps[receiver.z_mm].j_img, 0., atol=1e-7)
                for z in targets:
                    lengths = np.linalg.svd(maps[z].j_diff_m_per_rad, compute_uv=False) * 1000.
                    np.testing.assert_allclose(lengths, 50., atol=1e-6, rtol=0.)
                    np.testing.assert_allclose(maps[z].position_offset_m, 0., atol=1e-12)

    def test_finite_30_mrad_rays_reach_the_inserted_receiver(self):
        state = self.state
        phi = np.arange(16) * np.pi / 8.
        tx, ty = np.tan(.030) * np.array([np.cos(phi), np.sin(phi)])
        energy = np.array([-.5, 0., .5])[:, None]
        for preset, expected in (("stem_diffraction", "df"), ("camera_diffraction", "camera"),
                                 ("camera_imaging", "camera"), ("screen_imaging", "flu_screen"),
                                 ("screen_diffraction", "flu_screen")):
            with self.subTest(preset=preset):
                apply_thin_projector(state, preset)
                result = trace_postspecimen(state, 0., 0., tx, ty, energy)
                self.assertEqual(result["key"].shape, (3, 16))
                np.testing.assert_array_equal(result["key"], expected)
                receiver = next(p for p in state.recording_planes if p.key == expected)
                np.testing.assert_allclose(result["z_mm"], receiver.z_mm)
                radius = np.hypot(result["x_mm"][1], result["y_mm"][1])
                np.testing.assert_allclose(radius, 0. if preset.endswith("imaging") else 50. * np.tan(.030),
                                           atol=1e-6)

    def test_first_intercept_wins_and_uncollected_rays_are_not_hits(self):
        # Default pair must already be calibrated. A 60 mrad ray is inside
        # both annuli, but HAADF intercepts it before it can arrive at DF.
        state = self.state
        slopes = np.array([.005, .017, .030, .060, .130, 0.])
        x = np.array([0., 0., 0., 0., 0., 100e-6])
        hits = trace_postspecimen(state, x, 0., slopes, 0.)
        np.testing.assert_array_equal(hits["key"], [
            "bf", "", "df", "haadf", "projection_chamber_dpa_aperture", "column_wall"])
        self.assertLess(hits["z_mm"][-1], state.stem_detectors[0].z_mm)
        next(p for p in state.stem_detectors if p.key == "haadf").inserted = False
        after = trace_postspecimen(state, 0., 0., [.060], 0.)
        self.assertEqual(after["key"].tolist(), ["df"])

    def test_editor_switch_and_state_restore_preserve_illumination_and_mechanics(self):
        state = self.state
        fixed = _fixed_inputs(state)
        original = state.thin_lens_planes
        apply_projector_mode(state, "imaging")
        self.assertEqual(state.projector_mode, "image")
        self.assertEqual([p.key for p in state.recording_planes if p.inserted], ["camera"])
        self.assertFalse(any(p.readout_enabled for p in state.stem_detectors))
        self.assertEqual(_fixed_inputs(state), fixed)
        restored = _round_trip(state)
        self.assertEqual(capture_thin_actions(restored), capture_thin_actions(state))
        off_axis = trace_postspecimen(restored, 10e-9, 0., [.030], 0.)
        self.assertEqual(off_axis["key"].tolist(), ["camera"])
        self.assertAlmostEqual(float(np.hypot(off_axis["x_mm"], off_axis["y_mm"])[0]), 1., places=6)
        apply_projector_mode(restored, "diffraction")
        self.assertEqual(restored.projector_mode, "diffraction")
        self.assertEqual({p.key for p in restored.recording_planes if p.inserted}, {"bf", "df", "haadf"})
        self.assertTrue(all(p.readout_enabled for p in restored.stem_detectors))
        self.assertEqual(restored.thin_lens_planes, original)
        self.assertEqual(_fixed_inputs(restored), fixed)

    def test_unsupported_presets_and_changed_geometry_are_rejected_before_editing(self):
        state = self.state
        before = state.to_dict()
        for change in (dict(nanoprobe_range="large_angle"), dict(illumination_mode="TEM"),
                       dict(simulation_mode="ideal_coil"), dict(_propagation_energy_kev=200.)):
            with self.subTest(change=change), patch.multiple(state, create=True, **change):
                with self.assertRaises(ValueError):
                    apply_thin_projector(state, "camera_imaging")
        with self.assertRaises(ValueError):
            apply_thin_projector(state, "stem_imaging")
        with patch.dict(state.thin_lens_planes["diffraction_lens"], z_mm=1900.):
            with self.assertRaises(ValueError):
                apply_thin_projector(state, "camera_imaging")
        self.assertEqual(state.to_dict(), before)

    def test_reference_plane_and_leaving_normal(self):
        from temsim.editable_optics import _initial_thin_fields
        state = self.state
        self.assertEqual(diffraction_reference_plane(state)[1], state.fluorescent_screen.z_mm)
        apply_thin_projector(state, "camera_diffraction")
        self.assertEqual(diffraction_reference_plane(state)[1], state.camera.z_mm)
        for key in ("micro_probe", "nano_probe_large_angle"):
            apply_operating_mode_pair(state, key, "diffraction")
            self.assertNotIn("objective_postfield", {a.key for a in capture_thin_actions(state)})
            self.assertEqual(state.thin_lens_planes["diffraction_lens"]["field_t"],
                             _initial_thin_fields()["diffraction_lens"])
            apply_operating_mode_pair(state, "nano_probe", "diffraction")
            self.assertIn("objective_postfield", {a.key for a in capture_thin_actions(state)})
