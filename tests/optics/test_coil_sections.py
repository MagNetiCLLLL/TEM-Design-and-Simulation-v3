"""Electrical section defaults on the installed Ideal Coil column."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from temsim import coil_projector as relay, input_io
from temsim.editable_optics import lens_controls, select_optics_mode, set_coil_current
from temsim.ideal_coil_segments import FIELD, SCHEMA, axial_recipe, set_current_segments
from temsim.operating_modes import apply_operating_mode_pair, apply_projector_mode, initialize_editor_settings
from temsim.optics.column import default_state


KEYS = (relay.OBJECTIVE, *relay.PROJECTORS)
RATIOS = {key: (1., -.5) for key in KEYS}


def column():
    state = default_state()
    select_optics_mode(state, "coil")
    initialize_editor_settings(state)
    return state


def cells(state, key):
    winding, = state.lens_field_map_descriptors[key][FIELD]["windings"].values()
    return winding


class CoilSectionTests(unittest.TestCase):
    def test_installed_relay_keeps_four_real_images_and_50_mm_camera_length(self):
        import numpy as np
        from tools.nanoprobe_total_field.calibrate_coil_projection import (
            DRIVES, audit, column as field_basis, electric_audit, native_pairs,
        )
        from tools.nanoprobe_total_field.coil_spherical import measure
        from tools.nanoprobe_total_field.coil_spherical_field import spherical_integral
        from tools.nanoprobe_total_field.coil_regional_c3 import planes
        from temsim.gui.calculation_request import apply_request_numerics
        from tools.nanoprobe_total_field.diagnose_coil_waists import setup

        state = setup("nano_probe", projection="imaging")
        apply_request_numerics(state, "High accuracy", 100000, .05)
        state.ac_deflector.scan_enabled = state.descan_deflector.scan_enabled = False
        for plane in state.recording_planes:
            plane.inserted = plane.key == "camera"
        basis, _, _ = field_basis(state)
        keys = (*DRIVES, *KEYS)
        recipes = deepcopy(state.lens_field_map_descriptors)
        for probe in ("nano_probe", "micro_probe"):
            for mode in ("imaging", "diffraction"):
                with self.subTest(probe=probe, projection=mode):
                    apply_operating_mode_pair(state, probe, mode)
                    self.assertEqual(state.lens_field_map_descriptors, recipes)
                    currents = [state.ideal_coil_inputs[key]["current_a"] for key in keys]
                    rates = np.asarray(currents) @ basis
                    metrics = audit(rates)
                    caps = (2310., 2233., 1940.) if mode == "imaging" else (2310., 782., 1545.)
                    for drive, cap in zip(currents[-3:], caps, strict=True):
                        self.assertLess(abs(drive), cap)
                    self.assertLess(metrics["peak_abs_b_mm"] * np.tan(.030), 2.88)
                    pairs = native_pairs(state)
                    response = pairs["angular_response"]
                    trials = pairs["projection_trials"]
                    self.assertEqual(trials[-1]["camera_hits"], 4)
                    self.assertEqual(trials[-1]["tilt_mrad"], 30.)
                    if mode == "imaging":
                        self.assertEqual(len(metrics["intermediate_images_mm"]), 4)
                        # Evaluate the installed field on its original 0.05 mm grid.
                        # The entrance half of IL lies outside the centre interval.
                        z = np.linspace(state.sample.z_mm, state.camera.z_mm, len(rates[::2]))
                        _, _, integral = spherical_integral(z, rates[::2])
                        cs = {k: np.interp(v, z, integral) for k, v in planes(state, entrance=True).items()}
                        # Limit the cumulative term at each physical winding boundary.
                        for station, limit in (("OL_end", 46.21), ("DL_start", 45.52), ("DL", 46.21),
                                               ("DL_end", 46.68), ("IL_start", 46.84), ("IL", 48.71),
                                               ("camera", 48.74)):
                            self.assertLess(abs(cs[station]), limit, station)
                        # The 4,900x match spends some of the entrance reduction downstream.
                        # Keep the later contributions visible and bound them independently.
                        self.assertLess(abs(cs["P1"]-cs["IL"]), .039)
                        self.assertLess(abs(cs["P1_end"]-cs["IL_start"]), 1.93)
                        self.assertLess(abs(cs["P1_P2_midpoint"]-cs["DL_IL_midpoint"]), 1.95)
                        self.assertLess(abs(cs["camera"]-cs["1900"]), 2.49)
                        self.assertAlmostEqual(metrics["lab_position_gain_norm"], 4900., delta=.02)
                        # Transport includes the residual radial field in the scalar table.
                        # Bound the magnetic contribution separately, as for the C3 integral.
                        self.assertLess(abs(metrics["image_residual_b_mm"]), .002)
                        electric = electric_audit(state, rates, metrics)
                        linear_pm = abs(electric["image_residual_combined_b_mm"])*np.tan(.030)*1.e9
                        self.assertLess(linear_pm/metrics["lab_position_gain_norm"], .1)
                        self.assertLess(response["angular_gain_at_camera_mm"], 1.e-5)
                        self.assertEqual(len(response["reversals"]), 4)
                        self.assertAlmostEqual(trials[0]["position_gain"], 4900., delta=.02)
                        result = measure({"imaging": {"projection": mode, "paraxial": metrics,
                                                      "finite_pairs": pairs}})
                        self.assertLess(result["rms_30_mrad_um"], 1.316)
                        fit = result["fit_through_20_mrad"]
                        self.assertLess(abs(fit["radial_mm"]["C3"]), 48.74)
                        self.assertLess(abs(fit["radial_mm"]["C5"]), 7.8)
                        self.assertLess(abs(fit["tangential_mm"]["C5"]), 16.15)
                    else:
                        self.assertAlmostEqual(metrics["camera_length_mm"], 50., delta=.001)
                        self.assertAlmostEqual(response["angular_gain_at_camera_mm"], 50., delta=.001)
                        self.assertLess(abs(metrics["diffraction_residual_a_larmor"]), 1.e-5)

    def test_optional_recipe_and_schema(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(relay, "OPERATING_MODE_CONFIG_ROOT", folder))
        path = folder/"coil_sections.toml"
        read = relay.section_ratios.__wrapped__
        self.assertEqual(read(), {})
        path.write_text("", encoding="utf8")
        self.assertEqual(read(), {})
        settings = "[objective]\nobjective_lens = [2, -1, 0.5, 1.5]\n[projectors]\n"
        settings += "".join(f"{key} = []\n" for key in relay.PROJECTORS)
        path.write_text(settings, encoding="utf8")
        self.assertEqual(read(), {relay.OBJECTIVE: (2., -1., .5, 1.5)})
        for bad in ("nan", "inf", "true", "'a'"):
            path.write_text(settings.replace("0.5", bad), encoding="utf8")
            with self.assertRaises(ValueError):
                read()
        for bad in ("[imaging]\n", settings.replace("diffraction_lens", "bad_lens")):
            path.write_text(bad, encoding="utf8")
            with self.assertRaises(ValueError):
                read()

    def test_archive_without_sections_does_not_borrow_live_ratios(self):
        from temsim.immutable_json import json_digest
        from temsim.paths import CONFIG_ROOT

        payload = dict(schema=input_io.ARCHIVE_SCHEMA, config_root=str(CONFIG_ROOT), files=[])
        payload["digest"] = json_digest(payload)
        live = relay.section_ratios()
        with input_io.input_scope(dict(archive_inputs=payload)):
            self.assertEqual(relay.section_ratios(), {})
        self.assertEqual(relay.section_ratios(), live)

    @patch.object(relay, "section_ratios", return_value=RATIOS)
    def test_pack_order_turns_and_projection_changes(self, _):
        from temsim.instrument_snapshot import decode_instrument, encode_instrument
        state = column()
        windings = {key: lens_controls(state, key)["windings"] for key in KEYS}
        apply_operating_mode_pair(state, "nano_probe", "imaging")
        for key in KEYS:
            rows = cells(state, key)
            order = [-.5, 1., 1., -.5] if key == relay.OBJECTIVE else [1., -.5]
            self.assertEqual([cell["current_ratio"] for cell in rows], order)
            self.assertEqual(sum(cell["turn_count"] for cell in rows), windings[key][0]["turns"])
            self.assertEqual(windings[key], lens_controls(state, key)["windings"])
        original = deepcopy(state.lens_field_map_descriptors)
        set_coil_current(state, relay.OBJECTIVE, -1.25)
        set_coil_current(state, relay.PROJECTORS[0], 2.5)
        restored = decode_instrument(encode_instrument(state))
        with input_io.input_scope(restored):
            for mode in ("diffraction", "imaging"):
                apply_projector_mode(restored, mode)
                self.assertEqual(restored.lens_field_map_descriptors, original)
                self.assertAlmostEqual(lens_controls(restored, relay.OBJECTIVE)["ampere_turns"],
                                       -1.25*1160*.25)
            self.assertEqual(lens_controls(restored, relay.PROJECTORS[0])["current_a"], 2.5)

    @patch.object(relay, "section_ratios", return_value=RATIOS)
    def test_explicit_objective_manual_projector_and_removed_recipe_are_retained(self, _):
        state = column()
        set_coil_current(state, relay.OBJECTIVE, -2.)
        key = relay.PROJECTORS[-1]
        winding, = lens_controls(state, key)["windings"]
        manual = axial_recipe(winding["key"], [winding["turns"]], 2, current_ratios=[.2, .7])
        set_current_segments(state, key, manual)
        apply_operating_mode_pair(state, "nano_probe", "diffraction")
        self.assertEqual(state.lens_field_map_descriptors[key][FIELD], manual)
        self.assertEqual(lens_controls(state, relay.OBJECTIVE)["current_a"], -2.)
        self.assertNotIn(FIELD, state.lens_field_map_descriptors.get(relay.OBJECTIVE, {}))
        set_current_segments(state, key, dict(schema=SCHEMA, windings={}))
        apply_projector_mode(state, "imaging")
        apply_operating_mode_pair(state, "micro_probe", "diffraction")
        self.assertNotIn(FIELD, state.lens_field_map_descriptors.get(key, {}))

    def test_noninteger_turn_partition_cannot_partially_apply(self):
        state = column()
        before = state.to_dict()
        ratios = dict(RATIOS, objective_lens=(1., 0., -1.))
        with patch.object(relay, "section_ratios", return_value=ratios):
            with self.assertRaisesRegex(ValueError, "equal-width"):
                apply_operating_mode_pair(state, "nano_probe", "imaging")
        self.assertEqual(state.to_dict(), before)
