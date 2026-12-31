"""A preset for one field model must never drive a different executor."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from temsim.editable_auxiliary import _STATIONS, auxiliary_controls, set_auxiliary_strength
from temsim.editable_optics import select_optics_mode, set_coil_current, set_thin_lens
from temsim.coil_projector import PROJECTORS, working_points as relay_points
from temsim.editor_illumination import working_points
from temsim.operating_modes import (
    apply_operating_mode_pair, apply_projector_mode, load_operating_mode_catalog,
    mode_by_key, operating_catalog_key,
)
from temsim.optics.column import default_state
from temsim.thin_working_points import load_thin_working_points


class MethodIsolationTests(unittest.TestCase):
    def test_coil_presets_ignore_gaussian_drives_and_results(self):
        state = default_state()
        select_optics_mode(state, "coil")
        self.assertEqual(operating_catalog_key(state), "ideal_coil")
        set_coil_current(state, "projector_lens_1", -3.)
        before = deepcopy(state.ideal_coil_inputs["projector_lens_1"])
        expected = working_points("ideal_coil")["nano_probe"]
        c2 = next(l for l in state.lenses if l.key == "condenser_lens_2")
        c2.percent = 12.
        projector = next(l for l in state.lenses if l.key == "diffraction_lens")
        projector.percent = 11.
        legacy = load_operating_mode_catalog("unified")
        self.assertEqual(mode_by_key("nano_probe", legacy).targets["calibration_model"], "unified")
        for catalog in (None, legacy):
            result = apply_operating_mode_pair(state, "nano_probe", "diffraction", catalog=catalog)
            self.assertEqual(result.condenser.targets, {})
            self.assertEqual(result.condenser.devices, {})
            self.assertIn("Ideal coil", result.condenser.calibration_reference)
            self.assertAlmostEqual(state.condenser_aperture_2.diameter_mm, .1)
            self.assertEqual(c2.percent, 12.)
            self.assertEqual({k: state.ideal_coil_inputs[k]["current_a"] for k in expected}, expected)
            self.assertEqual(state.ideal_coil_inputs["projector_lens_1"], before)
            projection = apply_projector_mode(state, "imaging", catalog=catalog)
            self.assertEqual(projection.changed_devices, PROJECTORS)
            self.assertEqual({key: state.ideal_coil_inputs[key]["current_a"] for key in PROJECTORS},
                             relay_points()["imaging"])
            self.assertEqual(projector.percent, 11.)
        other = mode_by_key("nano_probe", load_operating_mode_catalog("ideal_coil"), column_name="C2")
        self.assertEqual(other.devices, {})
        self.assertEqual(other.targets, {})

    def test_thin_first_entry_and_return(self):
        state = default_state()
        select_optics_mode(state, "coil")
        projector = next(l for l in state.lenses if l.key == "diffraction_lens")
        projector.percent = 0.
        with patch("temsim.physics.posed_column_fields.capture_posed_column_fields",
                   side_effect=AssertionError("Must not import finite-field strengths")):
            select_optics_mode(state, "thin")
        self.assertNotEqual(state.thin_lens_planes["diffraction_lens"]["field_t"], 0.)
        for row in state.thin_lens_planes[_STATIONS].values():
            self.assertEqual((row["x"], row["y"]), (0., 0.))
        scan = auxiliary_controls(state, "ac_deflector:0")
        self.assertNotEqual((scan["x"], scan["y"]), (0., 0.))
        set_auxiliary_strength(state, "condenser_stigmator", x=.002, y=-.003)
        set_thin_lens(state, "objective_lens", field_t=.29)
        before = deepcopy(state.thin_lens_planes)
        select_optics_mode(state, "coil")
        apply_operating_mode_pair(state, "nano_probe", "diffraction")
        select_optics_mode(state, "thin")
        self.assertEqual(state.thin_lens_planes, before)
        result = apply_operating_mode_pair(state, "nano_probe", "diffraction")
        point = load_thin_working_points()["nano_probe"]
        self.assertEqual(result.condenser.targets, point.targets)
        self.assertEqual(state.thin_lens_planes["objective_lens"]["field_t"], point.lenses["objective_lens"].field_t)
        self.assertEqual(projector.percent, 0.)
        self.assertEqual(auxiliary_controls(state, "condenser_stigmator")["x"], .002)
        other = mode_by_key("nano_probe", load_operating_mode_catalog("ideal_thin"),
                            column_name="C3 + Probe Corrector + B-COR")
        self.assertEqual(other.targets, {})

    def test_thin_scan_diagnostic_retains_edited_stations(self):
        from dataclasses import replace
        from temsim.physics.instrument_magnetic import column_dipole_fields
        from temsim.physics.thin_optics import capture_thin_actions

        state = default_state()
        select_optics_mode(state, "thin")
        set_auxiliary_strength(state, "probe_qpol_quadrupole", x=.01, y=-.02)
        control = {a.key: a for a in capture_thin_actions(state)}
        ac = next(c for c in column_dipole_fields(state) if c.key == "ac_deflector:0")
        shifted = replace(ac, event_dx_rad=ac.event_dx_rad + 2e-6)
        events = [(shifted.event_z_mm, shifted.event_dx_rad, shifted.event_dy_rad)]
        with patch("temsim.physics.posed_column_fields.capture_posed_column_fields",
                   side_effect=AssertionError("Diagnostic changed the field model")):
            actual = {a.key: a for a in capture_thin_actions(state, events, diagnostic_dipoles=(shifted,))}
        key = "probe_qpol_quadrupole"
        self.assertEqual(actual[key].polynomial, control[key].polynomial)
        def x_kick(action):
            return next(v for i, j, v in action.polynomial if (i, j) == (1, 0))

        self.assertAlmostEqual(x_kick(actual[ac.key]) - x_kick(control[ac.key]), 2e-6, places=14)
        self.assertNotIn("external:0", actual)


if __name__ == "__main__":
    unittest.main()
