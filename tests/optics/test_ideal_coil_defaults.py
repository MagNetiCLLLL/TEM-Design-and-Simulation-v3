"""Exercise the electrical sources themselves, including unedited windings."""
import json
from types import SimpleNamespace
import unittest

from temsim.coil_winding import OWNER_CURRENT_FIELD
from temsim.editable_auxiliary import auxiliary_controls, set_auxiliary_strength
from temsim.editable_optics import lens_controls, select_optics_mode, set_coil_current, set_coil_winding
from temsim.operating_modes import apply_operating_mode_pair
from temsim.optics.column import default_state
from temsim.optics.model import State
from temsim.physics.transverse_coil_field import capture_transverse_coil_fields


def _round_fields(state):
    return {lens.key: lens_controls(state, lens.key) for lens in state.lenses if lens.enabled}


def _multipoles(state):
    return {field.key: field.potential for field in capture_transverse_coil_fields(state)
            if "multipole_order" in field.potential.provenance}


class IdealCoilDefaultsTests(unittest.TestCase):
    def test_ni_only_winding_ignores_legacy_magnitude_and_sign(self):
        from temsim.physics.copper_coil_field_provider import resolve_copper_coil_provider
        from temsim.physics.lens_field_provider import CoordinateRegistration, LensGeometryBinding

        winding = dict(key="pack", start_z_mm=10., end_z_mm=20., data=dict(
            mechanical_profile="magnetic_excitation_coil", field_source_key="test_lens",
            coil_ampere_turn_fraction=1., mechanical_inner_diameter_mm=5., mechanical_outer_diameter_mm=8.))
        geometry = dict(lens_assembly=dict(parts=[dict(key="test_lens", data={}), winding]))
        binding = LensGeometryBinding("test_lens", "geometry", "assembly", json.dumps(geometry))
        owner = SimpleNamespace(data={"air_core_reference_ampere_turns": 123.})
        state = SimpleNamespace(_resolved_assembly=SimpleNamespace(part=lambda key: owner))
        for enabled, expected in ((True, 123.), (False, 0.)):
            lens = SimpleNamespace(enabled=enabled, percent=25., polarity=-1)
            provider = resolve_copper_coil_provider(state, "test_lens", lens, binding, CoordinateRegistration())
            self.assertEqual(provider.potential.coils[0].ampere_turns, expected)

    def test_first_entry_after_legacy_presets_uses_installed_currents(self):
        baseline = default_state()
        select_optics_mode(baseline, "coil")
        lenses = _round_fields(baseline)
        for key, row in lenses.items():
            current = baseline._resolved_assembly.part(key).data[OWNER_CURRENT_FIELD]
            self.assertAlmostEqual(row["current_a"], current)
            self.assertAlmostEqual(row["ampere_turns"], current * row["turns"])
        multipoles = _multipoles(baseline)
        self.assertTrue({"probe_hp1_hexapole", "probe_hp2_hexapole"} <= multipoles.keys())
        for potential in multipoles.values():
            bias = tuple(potential.provenance["electrical"]["current_bias_a"])
            self.assertEqual(potential.currents_a, (bias + (0.,))[:2])
        fingerprints = {key: p.digest for key, p in multipoles.items()}

        for preset in ("micro_probe", "nano_probe", "nano_probe_large_angle"):
            with self.subTest(preset=preset):
                state = default_state()
                apply_operating_mode_pair(state, preset, "diffraction")
                select_optics_mode(state, "coil")
                self.assertEqual(_round_fields(state), lenses)
                self.assertEqual({key: p.digest for key, p in _multipoles(state).items()}, fingerprints)

    def test_manual_and_standby_currents_survive_edits_and_replay(self):
        state = default_state()
        select_optics_mode(state, "coil")
        c2, hp1 = "condenser_lens_2", "probe_hp1_hexapole"
        before = lens_controls(state, c2)
        pack, = before["windings"]
        set_coil_winding(state, c2, pack["key"], turns=2 * pack["turns"],
                         inner_diameter_mm=pack["inner_diameter_mm"], outer_diameter_mm=pack["outer_diameter_mm"],
                         axial_intervals_mm=pack["axial_intervals_mm"])
        self.assertAlmostEqual(lens_controls(state, c2)["ampere_turns"], 2 * before["ampere_turns"])
        set_coil_current(state, c2, -3.)
        set_auxiliary_strength(state, hp1, x=-.25, y=0.)
        lenses, hexapole = _round_fields(state), auxiliary_controls(state, hp1)
        self.assertEqual(lenses[c2]["ampere_turns"], -3. * lenses[c2]["turns"])
        self.assertEqual(hexapole["x"], -.25)

        for lens in state.lenses:
            lens.percent *= .5
            lens.polarity *= -1
        hp = next(c for c in state.corrector_elements if c.key == hp1)
        hp.strength_m3 *= .5
        hp.orientation_rad += .1
        for candidate in (state, State.from_dict(state.to_dict())):
            self.assertEqual(_round_fields(candidate), lenses)
            self.assertEqual(auxiliary_controls(candidate, hp1), hexapole)
