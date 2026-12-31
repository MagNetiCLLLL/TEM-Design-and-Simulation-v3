"""Regression checks for editable probe switches on the installed C3 column."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from temsim.editable_optics import select_optics_mode, set_coil_current, set_thin_lens
from temsim.editor_illumination import DRIVES, working_points, validated_edits
from temsim.operating_modes import (
    apply_condenser_mode, apply_operating_mode_pair, apply_projector_mode, initialize_editor_settings,
)
from temsim.optics.column import default_state


def _initial(method):
    state = default_state()
    select_optics_mode(state, method)
    initialize_editor_settings(state)
    apply_operating_mode_pair(state, "nano_probe", "diffraction")
    return state


def _drives(state):
    if state.simulation_mode == "ideal_thin":
        return {key: state.thin_lens_planes[key]["field_t"] for key in DRIVES}
    return {key: state.ideal_coil_inputs[key]["current_a"] for key in DRIVES}


def _outside_drives(state):
    values = state.to_dict()
    values.pop("illumination_mode")
    if state.simulation_mode == "ideal_thin":
        for key in DRIVES:
            values["thin_lens_planes"][key].pop("field_t")
    else:
        for key in DRIVES:
            values["ideal_coil_inputs"][key].pop("current_a")
    return values


def _set(state, key, value):
    if state.simulation_mode == "ideal_thin":
        set_thin_lens(state, key, field_t=value)
    else:
        set_coil_current(state, key, value)


class EditorIlluminationTests(unittest.TestCase):
    def test_independent_defaults_change_only_incident_lenses(self):
        for method in ("thin", "coil"):
            with self.subTest(method=method):
                state = _initial(method)
                points = working_points("ideal_" + method)
                self.assertNotEqual(points["micro_probe"], points["nano_probe"])
                self.assertEqual(_drives(state), points["nano_probe"])
                self.assertTrue(state.condenser_aperture_2.enabled)
                self.assertAlmostEqual(state.condenser_aperture_2.diameter_mm, .1)
                state.condenser_aperture_3.radius_mm = .040
                state.stem_detectors[0].inserted = False
                _set(state, "objective_lens", .275)
                _set(state, "projector_lens_1", -.125)
                hardware = state._resolved_assembly
                before = _outside_drives(state)
                for mode in ("micro_probe", "nano_probe"):
                    result = apply_condenser_mode(state, mode)
                    self.assertTrue(set(DRIVES) <= set(result.changed_devices))
                    self.assertEqual(_drives(state), points[mode])
                    self.assertIs(state._resolved_assembly, hardware)
                    self.assertEqual(_outside_drives(state), before)
                apply_projector_mode(state, "imaging")
                self.assertEqual(_drives(state), points["nano_probe"])

    def test_tuned_values_survive_a_profile_round_trip_and_explicit_reset(self):
        for method in ("thin", "coil"):
            with self.subTest(method=method):
                state = _initial(method)
                points = working_points("ideal_" + method)
                _set(state, DRIVES[0], .123)
                apply_condenser_mode(state, "micro_probe")
                self.assertEqual(_drives(state), points["micro_probe"])
                _set(state, DRIVES[1], -.234)
                payload = state.to_dict()
                state = type(state).from_dict(payload, resolved_assembly=state._resolved_assembly)
                apply_condenser_mode(state, "nano_probe")
                self.assertEqual(_drives(state), {**points["nano_probe"], DRIVES[0]: .123})
                apply_condenser_mode(state, "micro_probe")
                self.assertEqual(_drives(state), {**points["micro_probe"], DRIVES[1]: -.234})
                apply_operating_mode_pair(state, "nano_probe", "diffraction")
                self.assertEqual(_drives(state), points["nano_probe"])
                apply_condenser_mode(state, "micro_probe")
                self.assertEqual(_drives(state), {**points["micro_probe"], DRIVES[1]: -.234})
                apply_condenser_mode(state, "nano_probe")
                self.assertEqual(_drives(state), points["nano_probe"])

    def test_unsupported_columns_and_large_angle_retain_currents(self):
        state = _initial("coil")
        before = deepcopy(state.ideal_coil_inputs)
        result = apply_condenser_mode(state, "nano_probe_large_angle")
        self.assertEqual(state.ideal_coil_inputs, before)
        self.assertTrue(result.condenser.calibration_status.startswith("retained_"))
        with self.assertRaisesRegex(ValueError, "not calibrated"):
            apply_condenser_mode(state, "micro_probe", column_name="C3")
        self.assertEqual(state.ideal_coil_inputs, before)

    def test_invalid_or_partial_load_cannot_change_a_tuned_instrument(self):
        for row in ({"objective_lens": 1.}, {"projector_lens_1": 3.}, {DRIVES[0]: float("nan")}):
            with self.assertRaises(ValueError):
                validated_edits({"ideal_coil": {"micro_probe": row}})
        state = _initial("coil")
        _set(state, DRIVES[0], 5.125)
        before = state.to_dict()

        def fail_on_second(state, key, value):
            if key == DRIVES[1]:
                raise ValueError("Unavailable winding")
            set_coil_current(state, key, value)

        with patch("temsim.editable_optics.set_coil_current", side_effect=fail_on_second):
            with self.assertRaisesRegex(ValueError, "Unavailable winding"):
                apply_condenser_mode(state, "micro_probe")
        self.assertEqual(state.to_dict(), before)
