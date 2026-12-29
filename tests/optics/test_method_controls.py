"""Controls on a shared mechanical assembly stay local to each editable method."""
import json
import unittest

from temsim.editable_optics import select_optics_mode
from temsim.optics.column import default_state
from temsim.simulation_modes import normalise_profiles


def settings(state):
    gun = state.electron_gun
    return (state.illumination_mode, state.nanoprobe_range, state.projector_mode,
            state.column_current_limit_percent, state.step_mm, gun.emitter.ray_count,
            gun.emitter.emission_current_na, gun.emitter.angular_rms_mrad,
            gun.accelerator.high_tension_kv, gun.extractor.voltage_kv,
            state.condenser_aperture_2.radius_mm, state.condenser_aperture_2.offset_x_mm,
            state.camera.inserted, state.lenses[0].enabled,
            state.chromatic_aberration_enabled, state.probe_aberrations.copy())


class MethodControlsTests(unittest.TestCase):
    def test_shared_hosts_private_sources_apertures_and_presets(self):
        for initial, other in (("thin", "coil"), ("coil", "thin")):
            with self.subTest(first=initial):
                state = default_state()
                select_optics_mode(state, initial)
                default = settings(state)
                lens = state.lenses[0]
                aperture = state.condenser_aperture_2
                emitter = state.electron_gun.emitter
                assembly = state._resolved_assembly
                state.illumination_mode, state.nanoprobe_range, state.projector_mode = "TEM", "large_angle", "image"
                state.column_current_limit_percent = 65.
                state.step_mm = .07
                emitter.ray_count = 8760
                emitter.emission_current_na = 800.
                emitter.angular_rms_mrad = .4
                state.electron_gun.accelerator.high_tension_kv = 200.
                state.electron_gun.extractor.voltage_kv = 2.
                aperture.radius_mm, aperture.offset_x_mm = .028, .001
                state.camera.inserted = True
                lens.enabled = False
                state.chromatic_aberration_enabled = True
                state.probe_aberrations["defocus_nm"] = 1.
                edited = settings(state)
                select_optics_mode(state, initial)
                self.assertEqual(settings(state), edited)
                select_optics_mode(state, other)
                self.assertIs(lens, state.lenses[0])
                self.assertIs(aperture, state.condenser_aperture_2)
                self.assertIs(emitter, state.electron_gun.emitter)
                self.assertIs(assembly, state._resolved_assembly)
                self.assertEqual(settings(state), default)
                state.electron_gun.emitter.ray_count = 6780
                aperture.offset_x_mm = -.007
                other_settings = settings(state)
                select_optics_mode(state, initial)
                self.assertEqual(settings(state), edited)
                select_optics_mode(state, other)
                self.assertEqual(settings(state), other_settings)

    def test_inactive_sampling_and_apertures_survive_state_restore(self):
        state = default_state()
        select_optics_mode(state, "thin")
        state.electron_gun.emitter.sampling = None
        state.electron_gun.emitter.ray_count = 4200
        state.condenser_aperture_2.radius_mm = .04
        select_optics_mode(state, "coil")
        self.assertIsNotNone(state.electron_gun.emitter.sampling)
        state = type(state).from_dict(json.loads(json.dumps(state.to_dict())))
        select_optics_mode(state, "thin")
        self.assertEqual(state.condenser_aperture_2.radius_mm, .04)
        self.assertEqual(state.electron_gun.emitter.ray_count, 4200)
        self.assertIsNone(state.electron_gun.emitter.sampling)

    def test_controls_reject_mechanical_fields(self):
        for controls in ({"devices": {"condenser_lens_1": {"z_mm": 13}}, "gun": {}},
                         {"devices": {}, "gun": {"feg_tip": {"mechanical_length_mm": 4}}}):
            with self.assertRaises(ValueError):
                normalise_profiles({"unified": {"optical_controls": controls}})
