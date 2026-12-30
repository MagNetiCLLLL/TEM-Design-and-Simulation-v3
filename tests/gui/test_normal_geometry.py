"""The fixed Normal relay is an opt-in preview on its original FEM basis."""
import copy
import sys
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui.illumination_controls import FEMIlluminationDialog
from temsim.paths import bundled_root
from tools.nanoprobe_total_field import illumination


class NormalGeometryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.path = default_fem_profile()
        cls.profile = load_profile(cls.path)
        cls.relay = bundled_root() / "docs/nanoprobe/data/normal_geometry/relay.json"
        cls.base = load_profile(cls.path.with_name("relay-trial.json"))
        extra = ("condenser_lens_3/physical-pack-2", "adapter_lens", "probe_tl21_lens", "probe_tl22_lens")
        updates = cls.base["current_A"] | {key: cls.profile["current_A"][key] for key in extra}
        cls.fit = dict(cls.base, current_A=updates, normal_geometry="installed-100um-v1")

    def dialog(self, mode="nano_probe", trial=None, profile=None):
        def load(path):
            if path != self.relay:
                return load_profile(path)
            if isinstance(trial, Exception):
                raise trial
            return self.fit if trial is None else trial

        with patch("temsim.fem.profiles.load_profile", side_effect=load) as read:
            ui = FEMIlluminationDialog(mode, profile or self.profile, self.path)
            if mode == "nano_probe":
                ui.references.click()
        self.addCleanup(ui.close)
        if mode != "nano_probe":
            self.assertFalse(any(call.args[0] == self.relay for call in read.call_args_list))
        return ui

    def test_fixed_normal_preset_restores_an_independent_reference_trial(self):
        before = copy.deepcopy(self.profile)
        ui = self.dialog()
        ui.design.setCurrentIndex(ui.design.findData("installed"))
        self.assertNotIn("--relay", ui.arguments())
        ui.override.setChecked(True)
        ui.c2_override.setChecked(True)
        ui.c1.setValue(-9.5)
        ui.c2.setValue(.25)
        ui.aperture.setValue(60.)
        ui.focus.setCurrentIndex(ui.focus.findData("OL"))
        ui.design.setCurrentIndex(ui.design.findData("normal_geometry"))
        self.assertEqual(ui.design.currentText(), "Experimental · Higher-order geometry · 100 µm C2")
        for field in (ui.c1, ui.c2, ui.focus, ui.aperture, ui.angle, ui.offset, ui.spot, ui.large_correction):
            self.assertFalse(ui.layout().isRowVisible(field))
        for label in ("full energy spread", "no phase plate", "30 mrad", "4 column crossovers", "geometric"):
            self.assertIn(label, ui.note.text())
        ui.count.setCurrentText("16384")
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe", "--count", "16384",
                                          "--aperture-um", "100.0", "--relay", str(self.relay)])
        with (patch.object(sys, "argv", ["illumination", "unused", *ui.arguments()]),
              patch.object(illumination, "limit_worker"), patch.object(illumination, "run") as run):
            illumination.main()
        args = run.call_args.args[0]
        self.assertEqual((args.mode, args.relay, args.aperture_um), (["nano_probe"], self.relay, 100.))
        self.assertFalse(args.focus_lens or args.current or args.split or args.coupled)
        ui.design.setCurrentIndex(ui.design.findData("relay"))
        self.assertIn("C1=-9.5", ui.arguments())
        self.assertIn("C2=0.25", ui.arguments())
        self.assertNotIn(str(self.relay), ui.arguments())
        self.assertIn(str(ui.relay), ui.arguments())
        self.assertEqual(self.profile, before)

    def test_fixed_trial_is_not_offered_in_other_modes_or_with_missing_or_mismatched_assets(self):
        for mode in ("nano_probe_large_angle", "micro_probe"):
            ui = self.dialog(mode)
            self.assertEqual(ui.design.findData("normal_geometry"), -1)
            self.assertEqual(ui.design.currentData(), "tem_b" if mode == "micro_probe" else "coupled")
            self.assertNotIn("--relay", ui.arguments())
        for trial in (FileNotFoundError(), self.base, self.fit | dict(reference={}), self.fit | dict(current_A={})):
            ui = self.dialog(trial=trial)
            self.assertEqual(ui.design.findData("normal_geometry"), -1)
            self.assertGreaterEqual(ui.design.findData("relay"), 0)
        ui = self.dialog(profile=self.profile | dict(c2_aperture_um=60.))
        self.assertEqual(ui.design.findData("normal_geometry"), -1)
