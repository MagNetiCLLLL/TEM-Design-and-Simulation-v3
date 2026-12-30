"""Preview the refocused Normal excitation without changing the installed working point."""
import copy
import sys
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui.illumination_controls import FEMIlluminationDialog, relay_label
from temsim.paths import bundled_root
from tools.nanoprobe_total_field import illumination


class NormalFocusTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.path = default_fem_profile()
        cls.profile = load_profile(cls.path)
        base = bundled_root() / "docs/nanoprobe/data"
        cls.geometry = base / "normal_geometry/relay.json"
        cls.focus = base / "normal_focus/relay.json"
        cls.trial = load_profile(cls.geometry)
        for pack in (4, 5):
            cls.trial["current_A"][f"objective_lens/physical-pack-{pack}"] -= .001

    def dialog(self, mode="nano_probe", **overrides):
        def read(path):
            if path == self.focus:
                self.assertEqual(mode, "nano_probe")
                value = overrides.get("focus", self.trial)
                if isinstance(value, Exception):
                    raise value
                return value
            if path == self.geometry and overrides.get("missing_geometry"):
                raise FileNotFoundError
            return load_profile(path)

        with patch("temsim.fem.profiles.load_profile", side_effect=read):
            ui = FEMIlluminationDialog(mode, overrides.get("profile", self.profile), self.path)
            if mode == "nano_probe":
                ui.references.click()
        self.addCleanup(ui.close)
        return ui

    def test_fixed_specimen_relay_preserves_the_matched_launch_set(self):
        before = copy.deepcopy(self.profile)
        ui = self.dialog()
        ui.design.setCurrentIndex(ui.design.findData("installed"))
        ui.override.setChecked(True)
        ui.c2_override.setChecked(True)
        ui.aperture.setValue(10.)
        ui.focus.setCurrentIndex(ui.focus.findData("OL"))
        ui.offset.setValue(35.)
        ui.design.setCurrentIndex(ui.design.findData("normal_focus"))
        self.assertEqual(ui.design.currentText(), "Experimental · C50 and objective focus · 100 µm C2")
        for field in (ui.c1, ui.c2, ui.focus, ui.offset, ui.aperture, ui.angle):
            self.assertFalse(ui.layout().isRowVisible(field))
        for label in ("full energy spread", "no phase plate", "fixed specimen plane", "±100 nm", "separate"):
            self.assertIn(label, ui.note.text())
        self.assertEqual(ui.seed.value(), 1249)
        self.assertTrue(ui.seed.isEnabled())
        for seed in (1249, 0, 67981):
            ui.seed.setValue(seed)
            args = ui.arguments()
            self.assertLessEqual(args.count("--seed"), 1)
            with (patch.object(sys, "argv", ["illumination", "unused", *args]),
                  patch.object(illumination, "limit_worker"), patch.object(illumination, "run") as run):
                illumination.main()
            opts = run.call_args.args[0]
            self.assertEqual((opts.mode, opts.relay, opts.count, opts.seed, opts.aperture_um),
                             (["nano_probe"], self.focus, 4096, seed, 100.))
            self.assertFalse(opts.focus_lens or opts.current or opts.split or opts.coupled)
        ui.design.setCurrentIndex(ui.design.findData("normal_geometry"))
        comparison = ui.arguments()
        self.assertEqual(comparison, [str(self.geometry) if item == str(self.focus) else item for item in args])
        self.assertEqual(relay_label("nano_probe", comparison), "higher-order Normal relay")
        self.assertEqual(relay_label("nano_probe", args), "Normal C50 and objective focus")
        ui.design.setCurrentIndex(ui.design.findData("relay"))
        self.assertNotIn("--seed", ui.arguments())
        self.assertEqual(relay_label("nano_probe", ui.arguments()), "relay")
        self.assertEqual(self.profile, before)

    def test_unavailable_or_incompatible_trials_are_independent(self):
        for mode in ("nano_probe_large_angle", "micro_probe"):
            ui = self.dialog(mode)
            self.assertEqual(ui.design.findData("normal_focus"), -1)
            self.assertEqual(ui.design.currentData(), "tem_b" if mode == "micro_probe" else "coupled")
            self.assertNotIn("--relay", ui.arguments())
        currents = self.trial["current_A"] | {"objective_lens/physical-pack-4": 0.}
        for trial in (FileNotFoundError(), self.trial | dict(reference={}), self.trial | dict(current_A=currents),
                      self.trial | dict(normal_geometry="unrecognized")):
            ui = self.dialog(focus=trial)
            self.assertEqual(ui.design.findData("normal_focus"), -1)
            self.assertGreaterEqual(ui.design.findData("normal_geometry"), 0)
        ui = self.dialog(missing_geometry=True)
        self.assertGreaterEqual(ui.design.findData("normal_focus"), 0)
        self.assertEqual(ui.design.findData("normal_geometry"), -1)
        ui = self.dialog(profile=self.profile | dict(c2_aperture_um=75.))
        self.assertEqual(ui.design.findData("normal_focus"), -1)
