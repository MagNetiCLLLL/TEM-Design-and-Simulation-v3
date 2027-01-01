"""A single physical objective supplies both fields of the editable projector."""
import unittest
from unittest.mock import patch

from temsim import input_io
from temsim.coil_projector import OBJECTIVE, PROJECTORS, section_ratios, validated_edits, working_points
from temsim.editable_optics import lens_controls, select_optics_mode, set_coil_current
from temsim.operating_modes import (apply_condenser_mode, apply_operating_mode_pair,
                                    apply_projector_mode, initialize_editor_settings)
from temsim.optics.column import default_state


def column():
    state = default_state()
    select_optics_mode(state, "coil")
    initialize_editor_settings(state)
    return state


def projectors(state):
    return {key: state.ideal_coil_inputs[key]["current_a"] for key in PROJECTORS}


class CoilRelayTests(unittest.TestCase):
    def test_objective_packs_receive_one_series_current_at_initialization_only(self):
        from temsim.physics.unified_field_runtime import get_unified_field_runtime

        state = column()
        before = {key: lens_controls(state, key)["windings"] for key in (*PROJECTORS, OBJECTIVE)}
        current = working_points()["objective"][OBJECTIVE]
        result = apply_operating_mode_pair(state, "nano_probe", "diffraction")
        self.assertIn(OBJECTIVE, result.changed_devices)
        self.assertEqual(lens_controls(state, OBJECTIVE)["current_a"], current)
        self.assertEqual(projectors(state), working_points()["diffraction"])

        def packs():
            runtime = get_unified_field_runtime(state)
            owner = next(r.potential for r in runtime.snapshot.contributions if r.source_id == OBJECTIVE)
            return [p.ampere_turns for p in owner.coils]

        def expected(master):
            ratios = section_ratios().get(OBJECTIVE, (1.,))
            if len(set(ratios)) == 1:
                return [580*master*ratios[0]]*2
            side = [(580//len(ratios))*(master*ratio) for ratio in ratios]
            return [*reversed(side), *side]

        self.assertEqual(packs(), expected(current))
        set_coil_current(state, OBJECTIVE, -1.25)
        for mode in ("imaging", "diffraction"):
            apply_projector_mode(state, mode)
            self.assertEqual(projectors(state), working_points()[mode])
            for illumination in ("micro_probe", "nano_probe"):
                apply_condenser_mode(state, illumination)
                self.assertEqual(projectors(state), working_points()[mode])
                self.assertEqual(packs(), expected(-1.25))
        self.assertEqual(before, {key: lens_controls(state, key)["windings"] for key in (*PROJECTORS, OBJECTIVE)})

    def test_edited_currents_remain_separate_across_portable_and_dict_round_trips(self):
        from temsim.instrument_snapshot import encode_instrument, decode_instrument
        state = column()
        apply_operating_mode_pair(state, "micro_probe", "imaging")
        set_coil_current(state, PROJECTORS[0], -2.)
        apply_projector_mode(state, "diffraction")
        set_coil_current(state, PROJECTORS[2], -3.)
        state = type(state).from_dict(state.to_dict(), resolved_assembly=state._resolved_assembly)
        restored = decode_instrument(encode_instrument(state))
        with input_io.input_scope(restored):
            apply_projector_mode(restored, "imaging")
            self.assertEqual(projectors(restored), {**working_points()["imaging"], PROJECTORS[0]: -2.})
            apply_projector_mode(restored, "diffraction")
            self.assertEqual(projectors(restored), {**working_points()["diffraction"], PROJECTORS[2]: -3.})
            apply_projector_mode(restored, "diffraction")
            self.assertEqual(projectors(restored), working_points()["diffraction"])
            apply_projector_mode(restored, "imaging")
            self.assertEqual(projectors(restored)[PROJECTORS[0]], -2.)

    def test_invalid_or_partial_relay_leaves_the_entire_instrument_unchanged(self):
        for edits in ({"unknown": {}}, {"imaging": {OBJECTIVE: 6.}},
                      {"diffraction": {PROJECTORS[0]: float("nan")}}):
            with self.assertRaises(ValueError):
                validated_edits(edits)
        state = column()
        apply_operating_mode_pair(state, "micro_probe", "diffraction")
        set_coil_current(state, PROJECTORS[0], -2.5)
        before = state.to_dict()

        def fail_on_last(state, key, value):
            if key == PROJECTORS[-1]:
                raise ValueError("Unavailable projector")
            set_coil_current(state, key, value)

        with patch("temsim.editable_optics.set_coil_current", side_effect=fail_on_last):
            with self.assertRaisesRegex(ValueError, "Unavailable projector"):
                apply_projector_mode(state, "imaging")
            with self.assertRaisesRegex(ValueError, "Unavailable projector"):
                apply_operating_mode_pair(state, "nano_probe", "imaging")
        self.assertEqual(state.to_dict(), before)
        state.ideal_coil_inputs[PROJECTORS[-1]]["pack_currents_a"] = [1.]
        before = state.to_dict()
        with self.assertRaisesRegex(ValueError, "pack currents"):
            apply_projector_mode(state, "imaging")
        self.assertEqual(state.to_dict(), before)
