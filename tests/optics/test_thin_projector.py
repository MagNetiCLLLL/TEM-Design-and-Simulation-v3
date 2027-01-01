"""Thin projector checks using the live column, without firing the gun."""
import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.operating_modes import apply_condenser_mode, apply_operating_mode_pair, apply_projector_mode
from temsim.optics.direct_alignment import diffraction_reference_plane, diffraction_transfers
from temsim.physics.column_wall import active_column_bores
from temsim.physics.thin_optics import capture_thin_actions
from temsim.physics.thin_projection import trace_postspecimen
from temsim.thin_projector import PROJECTOR_KEYS, apply_thin_projector
from tools.validate_thin_projection import insert_test_receiver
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
                insert_test_receiver(state, preset.split("_")[0])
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
        result = apply_projector_mode(state, "imaging")
        self.assertEqual(result.changed_devices, PROJECTOR_KEYS)
        self.assertEqual(state.projector_mode, "image")
        self.assertEqual({p.key for p in state.recording_planes if p.inserted}, {"bf", "df", "haadf"})
        self.assertTrue(all(p.readout_enabled for p in state.stem_detectors))
        self.assertIs(state.thin_lens_planes["objective_postfield"], original["objective_postfield"])
        insert_test_receiver(state, "camera")
        self.assertEqual(_fixed_inputs(state), fixed)
        restored = _round_trip(state)
        self.assertEqual(capture_thin_actions(restored), capture_thin_actions(state))
        off_axis = trace_postspecimen(restored, 10e-9, 0., [.030], 0.)
        self.assertEqual(off_axis["key"].tolist(), ["camera"])
        self.assertAlmostEqual(float(np.hypot(off_axis["x_mm"], off_axis["y_mm"])[0]), 1., places=6)
        apply_projector_mode(restored, "diffraction")
        self.assertEqual(restored.projector_mode, "diffraction")
        self.assertEqual([p.key for p in restored.recording_planes if p.inserted], ["camera"])
        self.assertFalse(any(p.readout_enabled for p in restored.stem_detectors))
        self.assertAlmostEqual(diffraction_reference_plane(restored)[1], restored.camera.z_mm)
        insert_test_receiver(restored, "stem")
        apply_projector_mode(restored, "diffraction")
        self.assertEqual(restored.thin_lens_planes, original)
        self.assertEqual(_fixed_inputs(restored), fixed)

    def test_projection_changes_only_four_lenses_with_film_and_live_readout(self):
        from temsim.editable_optics import select_optics_mode
        from temsim.physics.recording_stop import active_tem_recording_plane, tem_projection_reference_plane

        from itertools import product
        for method, illumination in product(("thin", "coil"), ("nano_probe", "micro_probe", "nano_probe_large_angle")):
            with self.subTest(method=method, illumination=illumination):
                state = _round_trip(self.normal)
                select_optics_mode(state, method)
                apply_condenser_mode(state, illumination)
                state.fluorescent_screen.inserted = False
                state.camera.inserted = True
                state.sample.inserted = True
                state.sample.thickness_nm = 4.
                state.sample.scan_origin_x_nm = 1.
                state.sample.stem_image_enabled = True
                state.ac_deflector.scan_enabled = True
                state.descan_deflector.scan_enabled = True
                state.stem_detectors[0].readout_enabled = False
                state.stem_detectors[-1].inserted = False
                before = json.loads(json.dumps(state.to_dict()))
                if method == "coil":
                    # These pristine projector drives acquire their electrical
                    # sections on first use. Check the exact four recipes in
                    # both modes while retaining the full-state comparison.
                    from temsim.coil_projector import PROJECTORS, section_ratios
                    from temsim.ideal_coil_segments import FIELD, axial_recipe

                    ratios = section_ratios()
                    for key in PROJECTORS:
                        if not ratios.get(key):
                            continue
                        winding, = (part for part in state._resolved_assembly.parts
                                    if part.data.get("mechanical_profile") == "magnetic_excitation_coil"
                                    and part.data.get("field_source_key") == key)
                        recipe = axial_recipe(winding.key, (winding.data["winding_turn_count"],),
                                              len(ratios[key]), current_ratios=ratios[key])
                        before["lens_field_map_descriptors"][key] = {FIELD: json.loads(json.dumps(recipe))}
                self.assertIs(tem_projection_reference_plane(state), state.camera)
                with self.assertRaisesRegex(ValueError, "upstream STEM"):
                    active_tem_recording_plane(state)
                for mode in ("imaging", "diffraction"):
                    applied = apply_projector_mode(state, mode)
                    after = json.loads(json.dumps(state.to_dict()))
                    self.assertEqual(after["projector_mode"], "image" if mode == "imaging" else "diffraction")
                    after["projector_mode"] = before["projector_mode"]
                    if method == "thin":
                        self.assertEqual(applied.changed_devices, PROJECTOR_KEYS)
                        for key in PROJECTOR_KEYS:
                            after["thin_lens_planes"][key]["field_t"] = before["thin_lens_planes"][key]["field_t"]
                    else:
                        from temsim.coil_projector import PROJECTORS, working_points
                        self.assertEqual(applied.changed_devices, PROJECTORS)
                        for key, current in working_points()[mode].items():
                            relay = after["ideal_coil_inputs"].pop(key)
                            self.assertEqual(relay["current_a"], current)
                            self.assertEqual(set(relay), {"current_a", "current_source"})
                    self.assertEqual(after, before)

    def test_actual_thickness_edit_survives_portable_projection_round_trip(self):
        from temsim import input_io
        from temsim.instrument_snapshot import encode_instrument, decode_instrument
        from temsim.specimen.axial_geometry import set_sample_thickness

        state = self.state
        state.sample.inserted = True
        original = state.sample.upper_surface_z_mm
        post = state.thin_lens_planes["objective_postfield"].copy()
        set_sample_thickness(state, 4.)
        restored = decode_instrument(encode_instrument(state))
        with input_io.input_scope(restored):
            for mode in ("imaging", "diffraction"):
                self.assertEqual(apply_projector_mode(restored, mode).changed_devices, PROJECTOR_KEYS)
                self.assertTrue(restored.sample.inserted)
                self.assertEqual(restored.sample.thickness_nm, 4.)
                self.assertEqual(restored.sample.upper_surface_z_mm, original)
                self.assertEqual(restored.thin_lens_planes["objective_postfield"], post)

    def test_combined_and_illumination_presets_never_move_receivers_or_reset_descan(self):
        state = self.state
        state.camera.inserted = True
        state.descan_deflector.scan_enabled = True
        state.stem_detectors[0].readout_enabled = False
        state.stem_detectors[-1].inserted = False

        def receiver_state():
            return tuple((r.key, r.inserted, getattr(r, "readout_enabled", None)) for r in state.recording_planes)

        before = receiver_state()
        for mode in ("micro_probe", "nano_probe"):
            apply_condenser_mode(state, mode)
            self.assertEqual(receiver_state(), before)
            self.assertTrue(state.descan_deflector.scan_enabled)
            apply_operating_mode_pair(state, mode, "diffraction")
            self.assertEqual(receiver_state(), before)
            self.assertTrue(state.descan_deflector.scan_enabled)

    def test_unsupported_presets_and_changed_geometry_are_rejected_before_editing(self):
        state = self.state
        before = state.to_dict()
        for change in (dict(simulation_mode="ideal_coil"), dict(_propagation_energy_kev=200.)):
            with self.subTest(change=change), patch.multiple(state, create=True, **change):
                with self.assertRaises(ValueError):
                    apply_thin_projector(state, "camera_imaging")
        with self.assertRaises(ValueError):
            apply_thin_projector(state, "stem_imaging")
        with patch.dict(state.thin_lens_planes["diffraction_lens"], z_mm=1900.):
            with self.assertRaises(ValueError):
                apply_thin_projector(state, "camera_imaging")
        self.assertEqual(state.to_dict(), before)

    def test_illumination_cannot_target_the_projector_via_a_stored_point(self):
        from dataclasses import replace
        from temsim.thin_working_points import load_thin_working_points
        state = self.state
        state.condenser_aperture_2.radius_mm = .037
        before = json.dumps(state.to_dict(), sort_keys=True)
        point = load_thin_working_points()["nano_probe"]
        malformed = replace(point, lenses={**point.lenses, "projector_lens_1": point.lenses["condenser_lens_1"]})
        with patch("temsim.thin_working_points.load_thin_working_points", return_value={"nano_probe": malformed}):
            with self.assertRaisesRegex(ValueError, "Illumination cannot set projection devices"):
                apply_condenser_mode(state, "nano_probe")
        self.assertEqual(json.dumps(state.to_dict(), sort_keys=True), before)

    def test_projection_cannot_install_or_rewrite_the_objective(self):
        for present in (True, False):
            state = _round_trip(self.normal)
            if present:
                state.thin_lens_planes["objective_postfield"]["field_t"] *= .99
            else:
                del state.thin_lens_planes["objective_postfield"]
            before = json.dumps(state.to_dict(), sort_keys=True)
            with self.subTest(present=present), self.assertRaisesRegex(ValueError, "objective exit field"):
                apply_projector_mode(state, "imaging")
            self.assertEqual(json.dumps(state.to_dict(), sort_keys=True), before)

    def test_switching_illumination_preserves_edited_projection_and_reference(self):
        from temsim.editable_optics import set_thin_lens
        state = self.state
        for receiver in ("stem", "camera", "screen"):
            insert_test_receiver(state, receiver)
            for projection in ("diffraction", "imaging"):
                apply_projector_mode(state, projection)
                set_thin_lens(state, "diffraction_lens", field_t=.037)

                def downstream():
                    return (state.projector_mode, diffraction_reference_plane(state),
                            tuple(a for a in capture_thin_actions(state) if a.z_mm > state.sample.z_mm))

                expected = downstream()
                for key in ("micro_probe", "nano_probe_large_angle", "nano_probe"):
                    with self.subTest(receiver=receiver, projection=projection, illumination=key):
                        apply_condenser_mode(state, key)
                        self.assertEqual(downstream(), expected)

    def test_calibrated_projection_is_independent_of_illumination(self):
        state = self.state
        insert_test_receiver(state, "camera")
        z = state.camera.z_mm
        for illumination in ("micro_probe", "nano_probe_large_angle", "nano_probe"):
            apply_condenser_mode(state, illumination)
            with self.subTest(illumination=illumination):
                apply_projector_mode(state, "imaging")
                image = diffraction_transfers(state, [z])[z]
                np.testing.assert_allclose(np.linalg.svd(image.j_img, compute_uv=False), 100_000., rtol=1e-8)
                np.testing.assert_allclose(image.j_diff_m_per_rad, 0., atol=1e-10)
                apply_projector_mode(state, "diffraction")
                diffraction = diffraction_transfers(state, [z])[z]
                np.testing.assert_allclose(diffraction.j_img, 0., atol=1e-7)
                lengths = np.linalg.svd(diffraction.j_diff_m_per_rad, compute_uv=False) * 1000.
                np.testing.assert_allclose(lengths, 50., atol=1e-6, rtol=0.)
