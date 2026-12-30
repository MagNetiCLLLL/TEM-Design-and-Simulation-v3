"""Check dual-gap Normal, the shared-gap halo and the previous sixfold relay independently."""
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
        cls.halo = normal_default.relay_path()
        cls.trial = load_profile(cls.halo)

    def dialog(self, mode="nano_probe", *, trial=None, missing_sixfold=False):
        def read(path):
            if path == self.halo:
                # Parallel TEM checks the installed B drive configuration.
                # A Nanoprobe relay override must never be applied to it.
                if mode == "micro_probe":
                    self.assertEqual(path.name, "fem_normal.json")
                    return load_profile(path)
                self.assertEqual(mode, "nano_probe")
                if isinstance(trial, Exception):
                    raise trial
                return dict(self.trial if trial is None else trial)
            if path == self.sixfold and missing_sixfold:
                raise FileNotFoundError
            return load_profile(path)

        with (patch("temsim.fem.profiles.load_profile", side_effect=read),
              patch.object(normal_default, "load_profile", side_effect=read)):
            ui = FEMIlluminationDialog(mode, self.profile, self.path)
            if mode == "nano_probe":
                ui.references.click()
        self.addCleanup(ui.close)
        return ui

    def test_default_does_not_read_reference_designs(self):
        with patch("temsim.fem.profiles.load_profile", side_effect=AssertionError("unexpected archive")):
            ui = FEMIlluminationDialog("nano_probe", self.profile, self.path)
            self.addCleanup(ui.close)
            self.assertEqual(ui.arguments(), normal_default.dual_gap_options())
            self.assertEqual(ui.design.findData("normal_sixfold"), -1)

    def test_dual_gap_manual_overrides_do_not_change_other_presets(self):
        from temsim.fem.split_condenser import dual_gap_currents
        ui = self.dialog()
        self.assertEqual(ui.design.currentData(), normal_default.DUAL_GAP)
        self.assertEqual(relay_label("nano_probe", ui.arguments()), "Normal B relay")
        self.assertIn("Normal B relay", ui.note.text())
        defaults = dual_gap_currents()
        self.assertAlmostEqual(ui.c1.value(), defaults["C1"])
        self.assertAlmostEqual(ui.c2.value(), defaults["C2"])
        self.assertFalse(ui.focus.isEnabled())
        ui.override.setChecked(True)
        ui.c1.setValue(-5.5)
        args = illumination.parse_args(["new", *ui.arguments()])
        self.assertTrue(args.split_return)
        self.assertEqual(args.current, [("C1", -5.5)])
        self.assertFalse(args.split or args.coupled or args.focus_lens)
        self.assertEqual((args.count, args.aperture_um), (100000, 100.))
        ui.design.setCurrentIndex(ui.design.findData("installed"))
        self.assertFalse(ui.override.isChecked())
        self.assertNotIn("--current", ui.arguments())
        ui.design.setCurrentIndex(ui.design.findData(normal_default.DESIGN))
        self.assertEqual(ui.arguments(), normal_default.options())
        ui.design.setCurrentIndex(ui.design.findData(normal_default.DUAL_GAP))
        self.assertTrue(ui.override.isChecked())
        self.assertEqual(ui.c1.value(), -5.5)
        ui.c2_override.setChecked(True)
        ui.c2.setValue(1.25)
        args = illumination.parse_args(["new", *ui.arguments()])
        self.assertEqual(args.current, [("C1", -5.5), ("C2", 1.25)])

    def test_invalid_B_relay_does_not_disable_the_original_insert(self):
        config = (dict(C1=-7., C2=-1.), dict(projector_lens_1=1.))
        with patch("temsim.fem.split_condenser.dual_gap_configuration", return_value=config):
            ui = self.dialog()
        self.assertEqual(ui.design.currentData(), "unavailable")
        self.assertFalse(ui.trace.isEnabled())
        ui.design.setCurrentIndex(ui.design.findData(normal_default.DESIGN))
        self.assertEqual(ui.arguments(), normal_default.options())
        self.assertTrue(ui.trace.isEnabled())

    def test_halo_config_uses_launch_settings_and_honors_fixed_currents(self):
        ui = self.dialog()
        ui.design.setCurrentIndex(ui.design.findData("normal_halo"))
        self.assertEqual(ui.design.currentData(), "normal_halo")
        self.assertEqual(ui.arguments(), normal_default.options())
        ui.design.setCurrentIndex(ui.design.findData("installed"))
        self.assertIn("--reference", ui.arguments())
        ui.focus.setCurrentIndex(ui.focus.findData("OL"))
        ui.aperture.setValue(30.)
        ui.override.setChecked(True)
        ui.design.setCurrentIndex(ui.design.findData("normal_halo"))
        self.assertEqual(ui.design.currentText(), "tecnai\u6781\u9774 · Normal halo · 100 µm C2")
        for widget in (ui.c1, ui.c2, ui.focus, ui.offset, ui.aperture, ui.angle):
            self.assertFalse(ui.layout().isRowVisible(widget))
        for text in ("higher-order geometric", "sidelobes", "Cc is a diagnostic only",
                     "128-channel", "geometric diameters"):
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
                         (["nano_probe"], 16384, 67981, self.halo, 100.))
        self.assertFalse(args.focus_lens or args.current or args.coupled or args.split)
        ui.design.setCurrentIndex(ui.design.findData("normal_focus"))
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe", "--count", "16384", "--aperture-um",
                                          "100.0", "--relay", str(self.focus), "--seed", "67981"])
        self.assertEqual(relay_label("nano_probe", options), "Normal halo")
        self.assertEqual(relay_label("nano_probe", ui.arguments()), "Normal C50 and objective focus")

    def test_previous_sixfold_relay_keeps_matched_launches_and_its_own_label(self):
        ui = self.dialog()
        ui.count.setCurrentText("16384")
        ui.seed.setValue(67981)
        ui.design.setCurrentIndex(ui.design.findData("normal_sixfold"))
        self.assertEqual(ui.design.currentText(), "Previous · Sixfold and halo · 100 µm C2")
        for text in ("C50", "sixth intensity harmonic", "1 nm radius"):
            self.assertIn(text, ui.note.text())
        options = ui.arguments()
        self.assertEqual(options, ["--mode", "nano_probe", "--count", "16384", "--aperture-um",
                                   "100.0", "--relay", str(self.sixfold), "--seed", "67981"])
        ui.design.setCurrentIndex(ui.design.findData("normal_halo"))
        self.assertEqual(ui.arguments(), normal_default.options(count=16384, seed=67981))
        self.assertEqual(relay_label("nano_probe", options), "Normal sixfold and halo")

    def test_both_fixed_normal_presets_use_the_larger_launch_set(self):
        ui = self.dialog()
        self.assertEqual(ui.count.currentText(), "100000")
        for choice in ("normal_sixfold", "normal_focus", "normal_geometry", "installed", "coupled", "split", "relay"):
            with self.subTest(design=choice):
                ui.design.setCurrentIndex(ui.design.findData(choice))
                self.assertEqual(ui.count.currentText(), "4096")
                args = ui.arguments()
                self.assertEqual(args[args.index("--count")+1], "4096")
                ui.design.setCurrentIndex(ui.design.findData("normal_halo"))
                self.assertEqual(ui.arguments(), normal_default.options())
        ui.count.setCurrentText("4096")
        ui.design.setCurrentIndex(ui.design.findData("normal_focus"))
        ui.design.setCurrentIndex(ui.design.findData("normal_halo"))
        self.assertEqual(ui.arguments(), normal_default.options(count=4096))

    def test_halo_loads_only_for_normal_and_independently_of_the_prior_relay(self):
        for mode in ("nano_probe_large_angle", "micro_probe"):
            ui = self.dialog(mode)
            self.assertEqual(ui.design.findData("normal_halo"), -1)
            self.assertEqual(ui.design.findData("normal_sixfold"), -1)
            if mode == "micro_probe":
                self.assertEqual(ui.design.currentData(), "tem_b")
                self.assertEqual(ui.count.currentText(), "100000")
                self.assertEqual(ui.arguments(), ["--mode", mode, "--tem-b", "--count", "100000",
                                                  "--seed", "1249"])
            else:
                self.assertEqual(ui.design.currentData(), "coupled")
                self.assertEqual(ui.count.currentText(), "4096")
        for trial in (FileNotFoundError(), self.trial | {"reference": {}}, self.trial | {"current_A": {}}):
            ui = self.dialog(trial=trial)
            self.assertEqual(ui.design.findData("normal_halo"), -1)
            self.assertIn("unavailable", ui.design.currentText())
            self.assertFalse(ui.trace.isEnabled())
            with self.assertRaisesRegex(ValueError, "unavailable"):
                ui.arguments()
            ui.design.setCurrentIndex(ui.design.findData("normal_sixfold"))
            self.assertTrue(ui.trace.isEnabled())
            self.assertIn(str(self.sixfold), ui.arguments())
        ui = self.dialog(missing_sixfold=True)
        self.assertGreaterEqual(ui.design.findData("normal_halo"), 0)
        self.assertEqual(ui.design.findData("normal_sixfold"), -1)
        self.assertEqual(ui.arguments(), normal_default.dual_gap_options())
