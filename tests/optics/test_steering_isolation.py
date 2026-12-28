"""The same steering commands must mean the same thing on first and later entry."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.editable_auxiliary import thin_station_actions
from temsim.editable_optics import select_optics_mode
from temsim.optics.column import default_state
from temsim.simulation_modes import normalise_profiles


def beam_kick(state):
    actions, _ = thin_station_actions(state, (), include_hexapole=False)
    sheet = next(item for item in actions if item.key == "beam_deflector:0")
    zero = np.zeros(1)
    _, tx, _, ty = sheet.apply(zero, zero, zero, zero, np.ones(1))
    return tx[0], ty[0]


class SteeringIsolationTests(unittest.TestCase):
    def setUp(self):
        # Exercise method switching independently of any illumination preset.
        self.enterContext(patch("temsim.thin_working_points.apply_current_thin_working_point"))

    def test_first_entry_does_not_subtract_static_alignment(self):
        before, after = default_state(), default_state()
        select_optics_mode(after, "thin")
        for state in (before, after):
            state.beam_deflector.upper_x_mrad = .1
            state.beam_deflector.upper_y_mrad = -.04
            select_optics_mode(state, "thin")
        np.testing.assert_allclose(beam_kick(before), (1e-4, -4e-5), atol=1e-16)
        self.assertEqual(beam_kick(before), beam_kick(after))

    def test_deflectors_and_gun_round_trip_in_both_directions(self):
        for first, second in (("thin", "coil"), ("coil", "thin")):
            with self.subTest(first=first):
                state = default_state()
                lens = state.electron_gun.electrostatic_lens
                default_voltage = lens.voltage_kv
                select_optics_mode(state, first)
                lens.voltage_kv = .13
                state.electron_gun.deflector.upper_field_x_mt = .01
                state.beam_deflector.upper_x_mrad = .1
                state.condenser_deflector.lower_y_mrad = .2
                state.image_diffraction_deflector.upper_y_mrad = .3
                state.dp11_deflector.kick_y_mrad = .4
                state.dp12_scan_deflector.alignment_x_mrad = .5
                state.beam_deflector.thickness_mm += .25
                thickness = state.beam_deflector.thickness_mm
                select_optics_mode(state, second)
                self.assertEqual(lens.voltage_kv, default_voltage)
                self.assertEqual(state.electron_gun.deflector.upper_field_x_mt, 0.)
                self.assertEqual(state.beam_deflector.upper_x_mrad, 0.)
                self.assertEqual(state.condenser_deflector.lower_y_mrad, 0.)
                self.assertEqual(state.image_diffraction_deflector.upper_y_mrad, 0.)
                self.assertEqual(state.dp11_deflector.kick_y_mrad, 0.)
                self.assertEqual(state.dp12_scan_deflector.alignment_x_mrad, 0.)
                self.assertEqual(state.beam_deflector.thickness_mm, thickness)
                lens.voltage_kv = .21
                state.beam_deflector.upper_x_mrad = -.25
                state = type(state).from_dict(json.loads(json.dumps(state.to_dict())))
                select_optics_mode(state, first)
                self.assertEqual(state.electron_gun.electrostatic_lens.voltage_kv, .13)
                self.assertEqual(state.electron_gun.deflector.upper_field_x_mt, .01)
                self.assertEqual(state.beam_deflector.upper_x_mrad, .1)
                self.assertEqual(state.condenser_deflector.lower_y_mrad, .2)
                self.assertEqual(state.image_diffraction_deflector.upper_y_mrad, .3)
                self.assertEqual(state.dp11_deflector.kick_y_mrad, .4)
                self.assertEqual(state.dp12_scan_deflector.alignment_x_mrad, .5)
                select_optics_mode(state, second)
                self.assertEqual(state.electron_gun.electrostatic_lens.voltage_kv, .21)
                self.assertEqual(state.beam_deflector.upper_x_mrad, -.25)

    def test_scan_and_descan_commands_are_private_on_shared_hosts(self):
        state = default_state()
        select_optics_mode(state, "coil")
        ac, descan = state.ac_deflector, state.descan_deflector
        matrix = ac.scan_command_matrix_mrad
        ac.scan_enabled = descan.scan_enabled = False
        ac.wobble_enabled = True
        ac.wobble_amplitude_y_mrad = .31
        ac.set_scan_command_matrix_mrad(((.42, .04), (0., .43)))
        descan.kick_x_mrad = .3
        select_optics_mode(state, "thin")
        self.assertIs(ac, state.ac_deflector)
        self.assertIs(descan, state.descan_deflector)
        self.assertTrue(ac.scan_enabled and descan.scan_enabled)
        self.assertFalse(ac.wobble_enabled)
        self.assertEqual(ac.scan_command_matrix_mrad, matrix)
        self.assertEqual(descan.kick_x_mrad, 0.)
        select_optics_mode(state, "coil")
        self.assertFalse(ac.scan_enabled or descan.scan_enabled)
        self.assertTrue(ac.wobble_enabled)
        self.assertEqual(ac.wobble_amplitude_y_mrad, .31)
        self.assertEqual(descan.kick_x_mrad, .3)

    def test_inactive_gun_family_keeps_separate_voltages(self):
        state = default_state()
        select_optics_mode(state, "thin")
        feg_default = state.electron_gun.electrostatic_lens.voltage_kv
        state.electron_gun.electrostatic_lens.voltage_kv = .18
        state.select_electron_gun("thermionic")
        thermionic_default = state.electron_gun.electrostatic_lens.voltage_kv
        state.electron_gun.electrostatic_lens.voltage_kv = 1.23
        select_optics_mode(state, "coil")
        self.assertEqual(state.electron_gun.electrostatic_lens.voltage_kv, thermionic_default)
        state.select_electron_gun("cold_feg")
        self.assertEqual(state.electron_gun.electrostatic_lens.voltage_kv, feg_default)
        select_optics_mode(state, "thin")
        self.assertEqual(state.electron_gun.electrostatic_lens.voltage_kv, .18)
        state.select_electron_gun("thermionic")
        self.assertEqual(state.electron_gun.electrostatic_lens.voltage_kv, 1.23)

    def test_profile_persists_active_and_inactive_drives(self):
        from temsim.assembly.catalog import AssemblyCatalog
        from temsim.paths import INSTRUMENT_CONFIG_ROOT
        from temsim.profile_io import apply_profile_values, read_profile, save_profile

        state = default_state()
        select_optics_mode(state, "coil")
        state.beam_deflector.upper_x_mrad = .08
        state.electron_gun.electrostatic_lens.voltage_kv = .11
        select_optics_mode(state, "thin")
        state.beam_deflector.upper_x_mrad = -.21
        state.electron_gun.electrostatic_lens.voltage_kv = .15
        catalog = AssemblyCatalog(INSTRUMENT_CONFIG_ROOT)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "steering.toml"
            save_profile(path, state, catalog.selection_for_resolved(state._resolved_assembly))
            _, values = read_profile(path)
        restored = default_state()
        apply_profile_values(restored, values)
        self.assertEqual(restored.beam_deflector.upper_x_mrad, -.21)
        self.assertEqual(restored.electron_gun.electrostatic_lens.voltage_kv, .15)
        select_optics_mode(restored, "coil")
        self.assertEqual(restored.beam_deflector.upper_x_mrad, .08)
        self.assertEqual(restored.electron_gun.electrostatic_lens.voltage_kv, .11)

    def test_steering_profiles_cannot_replace_geometry(self):
        with self.assertRaises(ValueError):
            normalise_profiles({"ideal_thin": {"steering": {"beam_deflector": {"z_mm": 75.}}}})
