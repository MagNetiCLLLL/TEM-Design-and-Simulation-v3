"""Live controls must exercise the signed field/current of the active optical method."""
from copy import deepcopy
from dataclasses import replace
import unittest
from unittest.mock import patch

from temsim.editable_optics import lens_controls, select_optics_mode
from temsim.interactive_calculation import (
    CalculationRange, InteractivePlan, apply_live_tuning_values, available_controls, validate_plan,
    _assign, _control_value,
)
from temsim.optics.column import default_state
from temsim.physics.thin_optics import capture_thin_actions


C1 = "condenser_lens_1"
P2 = "projector_lens_2"


def drives(state):
    return {c.key: c for c in available_controls(state) if c.group in ("thin_lens", "coil_lens")}


def axis(c):
    return CalculationRange(c, -2000., 2000.)


class LiveLensTuningTests(unittest.TestCase):
    def test_native_drives_change_the_real_field_and_preserve_the_other_method(self):
        state = default_state()
        select_optics_mode(state, "thin")
        thin = drives(state)
        self.assertEqual({c.identity for c in thin.values()},
                         {f"thin_lens:{lens.key}:field_t" for lens in state.lenses if lens.enabled})
        self.assertNotIn("lens", {c.group for c in available_controls(state)})
        self.assertEqual(thin[C1].unit, "T")
        before = {a.key: a for a in capture_thin_actions(state)}
        field = -.5*thin[C1].current
        apply_live_tuning_values(state, [(axis(thin[C1]), field)])
        after = {a.key: a for a in capture_thin_actions(state)}
        self.assertAlmostEqual(after[C1].power_m1, .25*before[C1].power_m1)
        self.assertAlmostEqual(after[C1].rotation_rad, -.5*before[C1].rotation_rad)
        self.assertEqual(after[P2], before[P2])
        self.assertEqual(_control_value(state, thin[C1]), field)

        select_optics_mode(state, "coil")
        coil = drives(state)
        self.assertEqual({c.identity for c in coil.values()},
                         {f"coil_lens:{lens.key}:current_a" for lens in state.lenses if lens.enabled})
        self.assertNotIn("lens", {c.group for c in available_controls(state)})
        self.assertEqual(coil[P2].unit, "A")
        for key, c in coil.items():
            self.assertEqual(c.current, lens_controls(state, key)["current_a"])
        with self.assertRaisesRegex(ValueError, "component changed"):
            apply_live_tuning_values(state, [(axis(thin[C1]), .003)])
        apply_live_tuning_values(state, [(axis(coil[P2]), -3.25)])
        projected = lens_controls(state, P2)
        self.assertAlmostEqual(projected["ampere_turns"], -3.25*projected["turns"])
        self.assertEqual(_control_value(state, coil[C1]), coil[C1].current)
        self.assertEqual(_control_value(state, coil[P2]), -3.25)
        self.assertNotIn(C1, state.ideal_coil_inputs)
        select_optics_mode(state, "thin")
        self.assertEqual(drives(state)[C1].current, field)
        self.assertEqual(drives(state)[P2].current, thin[P2].current)
        with self.assertRaisesRegex(ValueError, "component changed"):
            apply_live_tuning_values(state, [(axis(coil[P2]), 0.)])
        select_optics_mode(state, "coil")
        self.assertEqual(drives(state)[P2].current, -3.25)

    def test_private_endpoint_validation_and_failed_combination_leave_every_drive_untouched(self):
        for mode in ("thin", "coil"):
            with self.subTest(mode=mode):
                state = default_state()
                select_optics_mode(state, mode)
                c = drives(state)[C1]
                ap = next(c for c in available_controls(state)
                          if c.key == "condenser_aperture_2" and c.field == "diameter_mm")
                deflector = next(c for c in available_controls(state) if c.group == "deflector")
                before = deepcopy(state.to_dict())
                ranges = (axis(c), CalculationRange(ap, .001, .01), CalculationRange(deflector, -.01, .01))
                with patch("temsim.interactive_calculation.detached_state", side_effect=AssertionError):
                    validate_plan(state, InteractivePlan(ranges, 1 << 24, precompute=False))
                    with self.assertRaisesRegex(ValueError, "clear bore"):
                        validate_plan(state, InteractivePlan((CalculationRange(ap, .01, 1000.),),
                                                             1 << 24, precompute=False))
                with self.assertRaisesRegex(ValueError, "clear bore"):
                    apply_live_tuning_values(state, [(axis(c), .001), (axis(ap), 1000.)])
                with self.assertRaisesRegex(ValueError, "only once"):
                    apply_live_tuning_values(state, [(axis(c), .001), (axis(c), .002)])
                for other in (replace(c, field="percent"), replace(c, stage="readout")):
                    with self.assertRaisesRegex(ValueError, "component changed"):
                        apply_live_tuning_values(state, [(axis(other), .1)])
                apply_live_tuning_values(state, [(axis(c), c.current)])
                self.assertEqual(state.to_dict(), before)

    def test_bank_point_assignment_and_drive_readback_do_not_use_percent(self):
        for mode in ("thin", "coil"):
            with self.subTest(mode=mode):
                state = default_state()
                select_optics_mode(state, mode)
                c = drives(state)[C1]
                validate_plan(state, InteractivePlan((axis(c),), 1 << 24))
                previous = next(lens.percent for lens in state.lenses if lens.key == C1)
                _assign(state, c, -.17)
                self.assertEqual(_control_value(state, c), -.17)
                self.assertEqual(lens_controls(state, C1)[c.field], -.17)
                self.assertEqual(next(lens.percent for lens in state.lenses if lens.key == C1), previous)

    def test_hidden_or_separately_driven_windings_are_never_replaced(self):
        state = default_state()
        select_optics_mode(state, "coil")
        c1 = drives(state)[C1]
        state.ideal_coil_inputs[C1] = {"pack_currents_a": [1., -1.]}
        self.assertNotIn(C1, drives(state))
        with self.assertRaisesRegex(ValueError, "component changed"):
            apply_live_tuning_values(state, [(axis(c1), .5)])
        self.assertEqual(state.ideal_coil_inputs[C1]["pack_currents_a"], [1., -1.])
        del state.ideal_coil_inputs[C1]
        next(lens for lens in state.lenses if lens.key == C1).enabled = False
        self.assertNotIn(C1, drives(state))
