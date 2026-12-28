"""Check the sixfold and halo preview independently of any installed experimental results."""
import sys
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from temsim.fem import normal_default
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui.illumination_controls import FEMIlluminationDialog, relay_label
from temsim.paths import bundled_root
from tools.nanoprobe_total_field import illumination


class NormalSixfoldTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.path = default_fem_profile()
        cls.profile = load_profile(cls.path)
        root = bundled_root() / "docs/nanoprobe/data"
        cls.focus = root / "normal_focus/relay.json"
        cls.sixfold = root / "normal_sixfold/relay.json"
        cls.trial = load_profile(cls.focus)

    def dialog(self, mode="nano_probe", *, trial=None, missing_focus=False):
        def read(path):
            if path == self.sixfold:
                self.assertEqual(mode, "nano_probe")
                if isinstance(trial, Exception):
                    raise trial
                return self.trial if trial is None else trial
            if path == self.focus and missing_focus:
                raise FileNotFoundError
            return load_profile(path)

        with patch("temsim.fem.profiles.load_profile", side_effect=read):
            ui = FEMIlluminationDialog(mode, self.profile, self.path)
        self.addCleanup(ui.close)
        return ui

    def test_sixfold_preview_reuses_launch_settings_and_honors_fixed_currents(self):
        ui = self.dialog()
        self.assertEqual(ui.design.currentData(), "normal_sixfold")
        self.assertEqual(ui.arguments(), normal_default.options())
        ui.design.setCurrentIndex(ui.design.findData("installed"))
        self.assertIn("--reference", ui.arguments())
        ui.focus.setCurrentIndex(ui.focus.findData("OL"))
        ui.aperture.setValue(30.)
        ui.override.setChecked(True)
        ui.design.setCurrentIndex(ui.design.findData("normal_sixfold"))
        self.assertEqual(ui.design.currentText(), "Default · Sixfold and halo · 100 µm C2")
        for widget in (ui.c1, ui.c2, ui.focus, ui.offset, ui.aperture, ui.angle):
            self.assertFalse(ui.layout().isRowVisible(widget))
        for text in ("C50", "sixth intensity harmonic", "1 nm radius", "128-channel", "geometric diameters"):
            self.assertIn(text, ui.note.text())
        self.assertEqual((ui.count.currentText(), ui.seed.value()), (str(normal_default.COUNT), 1249))
        ui.count.setCurrentText("16384")
        ui.seed.setValue(67981)
        options = ui.arguments()
        with (patch.object(sys, "argv", ["illumination", "unused", *options]),
              patch.object(illumination, "limit_worker"), patch.object(illumination, "run") as run):
            illumination.main()
        args = run.call_args.args[0]
        self.assertEqual((args.mode, args.count, args.seed, args.relay, args.aperture_um),
                         (["nano_probe"], 16384, 67981, self.sixfold, 100.))
        self.assertFalse(args.focus_lens or args.current or args.coupled or args.split)
        ui.design.setCurrentIndex(ui.design.findData("normal_focus"))
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe", "--count", "16384", "--aperture-um",
                                          "100.0", "--relay", str(self.focus), "--seed", "67981"])
        self.assertEqual(relay_label("nano_probe", options), "Normal sixfold and halo")
        self.assertEqual(relay_label("nano_probe", ui.arguments()), "Normal C50 and objective focus")

    def test_only_the_default_normal_design_uses_the_larger_launch_set(self):
        ui = self.dialog()
        self.assertEqual(ui.count.currentText(), "100000")
        for choice in ("normal_focus", "normal_geometry", "installed", "coupled", "split", "relay"):
            with self.subTest(design=choice):
                ui.design.setCurrentIndex(ui.design.findData(choice))
                self.assertEqual(ui.count.currentText(), "4096")
                args = ui.arguments()
                self.assertEqual(args[args.index("--count")+1], "4096")
                ui.design.setCurrentIndex(ui.design.findData("normal_sixfold"))
                self.assertEqual(ui.arguments(), normal_default.options())
        ui.count.setCurrentText("4096")
        ui.design.setCurrentIndex(ui.design.findData("normal_focus"))
        ui.design.setCurrentIndex(ui.design.findData("normal_sixfold"))
        self.assertEqual(ui.arguments(), normal_default.options(count=4096))

    def test_sixfold_loads_only_for_normal_and_independently_of_the_prior_relay(self):
        for mode in ("nano_probe_large_angle", "micro_probe"):
            ui = self.dialog(mode)
            self.assertEqual(ui.design.findData("normal_sixfold"), -1)
            self.assertEqual(ui.design.currentData(), "coupled")
            self.assertEqual(ui.count.currentText(), "4096")
        for trial in (FileNotFoundError(), self.trial | {"reference": {}}, self.trial | {"current_A": {}}):
            ui = self.dialog(trial=trial)
            self.assertEqual(ui.design.findData("normal_sixfold"), -1)
            self.assertIn("unavailable", ui.design.currentText())
            self.assertFalse(ui.trace.isEnabled())
            with self.assertRaisesRegex(ValueError, "unavailable"):
                ui.arguments()
            ui.design.setCurrentIndex(ui.design.findData("normal_focus"))
            self.assertTrue(ui.trace.isEnabled())
            self.assertIn(str(self.focus), ui.arguments())
        ui = self.dialog(missing_focus=True)
        self.assertGreaterEqual(ui.design.findData("normal_sixfold"), 0)
        self.assertEqual(ui.design.findData("normal_focus"), -1)
