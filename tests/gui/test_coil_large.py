"""Verify the independent objective coil FEM replay in Large Angle only."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui.illumination_controls import FEMIlluminationDialog
from temsim.gui.joint_fem_page import _probe_summary, _trial_excitation
from temsim.paths import bundled_root
from tools.nanoprobe_total_field import illumination


class CoilLargeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.path = default_fem_profile()
        cls.profile = load_profile(cls.path)

    def dialog(self, mode):
        ui = FEMIlluminationDialog(mode, self.profile, self.path)
        self.addCleanup(ui.close)
        return ui

    def test_coil_and_inverse_field_use_separate_plans_and_paired_launch_defaults(self):
        def profile(path):
            if path.parent.name == "large_angle_coil":
                return {"foil_diameter_um": 2.875}
            return load_profile(path)

        with patch("temsim.fem.profiles.load_profile", side_effect=profile):
            ui = self.dialog("nano_probe_large_angle")
        default = ui.arguments()
        ui.design.setCurrentIndex(ui.design.findData("coil_large"))
        self.assertEqual(ui.design.currentText(), "Experimental · Objective coil FEM · 200 µm C1")
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe_large_angle", "--coil-large-angle",
                                          "--count", "524288", "--seed", "98731"])
        for label in ("2.875 µm C2 insert", "coil geometry", "7 energy channels", "objective_wave.py"):
            self.assertIn(label, ui.note.text())
        for control in (ui.focus, ui.spot, ui.aperture, ui.c1, ui.c2, ui.large_correction):
            self.assertFalse(ui.layout().isRowVisible(control))
        ui.design.setCurrentIndex(ui.design.findData("objective_large"))
        self.assertEqual(ui.arguments()[2:], ["--objective-large-angle", "--count", "524288", "--seed", "98731"])
        self.assertNotIn("coil geometry", ui.note.text())
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertEqual(ui.arguments(), default)
        for mode in ("nano_probe", "micro_probe"):
            self.assertEqual(self.dialog(mode).design.findData("coil_large"), -1)

    def test_geometric_fit_uses_its_own_fixed_plan_only_in_large_angle(self):
        def profile(path):
            if path.parent.name == "large_angle_geometric":
                return {"foil_diameter_um": 2.85}
            return load_profile(path)

        with patch("temsim.fem.profiles.load_profile", side_effect=profile):
            ui = self.dialog("nano_probe_large_angle")
        original = ui.arguments()
        ui.design.setCurrentIndex(ui.design.findData("geometric_large"))
        self.assertEqual(ui.design.currentText(), "Experimental · Higher-order geometry · 200 µm C1")
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe_large_angle", "--geometric-large-angle",
                                          "--count", "524288", "--seed", "98731"])
        for label in ("2.85 µm C2 insert", "coil geometry", "5 column crossovers", "35 mrad",
                      "7 energy channels", "Cc is a diagnostic only", "geometric_wave.py"):
            self.assertIn(label, ui.note.text())
        for control in (ui.focus, ui.spot, ui.aperture, ui.c1, ui.c2, ui.large_correction):
            self.assertFalse(ui.layout().isRowVisible(control))
        ui.design.setCurrentIndex(ui.design.findData("coil_large"))
        self.assertNotIn("geometric_wave.py", ui.note.text())
        self.assertEqual(ui.arguments()[2], "--coil-large-angle")
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertEqual(ui.arguments(), original)
        for mode in ("nano_probe", "micro_probe"):
            self.assertEqual(self.dialog(mode).design.findData("geometric_large"), -1)

    def test_outer_correction_is_a_separate_large_angle_choice(self):
        def profile(path):
            if path.parent.name == "large_angle_outer":
                return {"foil_diameter_um": 2.85}
            return load_profile(path)

        with patch("temsim.fem.profiles.load_profile", side_effect=profile):
            ui = self.dialog("nano_probe_large_angle")
        original = ui.arguments()
        ui.design.setCurrentIndex(ui.design.findData("outer_large"))
        self.assertEqual(ui.design.currentText(), "Experimental · C83, C90 and outer current · 200 µm C1")
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe_large_angle", "--outer-large-angle",
                                          "--count", "524288", "--seed", "98731"])
        for label in ("2.85 µm C2 insert", "coil geometry", "5 column crossovers", "35 mrad",
                      "C83, C90", "threefold", "integrated outer current", "7 energy channels",
                      "Cc is a diagnostic only", "geometric_wave.py"):
            self.assertIn(label, ui.note.text())
        for control in (ui.focus, ui.spot, ui.aperture, ui.c1, ui.c2, ui.large_correction):
            self.assertFalse(ui.layout().isRowVisible(control))
        ui.design.setCurrentIndex(ui.design.findData("geometric_large"))
        self.assertEqual(ui.arguments()[2], "--geometric-large-angle")
        self.assertNotIn("C83", ui.note.text())
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertEqual(ui.arguments(), original)
        for mode in ("nano_probe", "micro_probe"):
            self.assertEqual(self.dialog(mode).design.findData("outer_large"), -1)

    def test_worker_routes_fem_coils_without_optical_overrides(self):
        for name in ("coil", "geometric", "outer"):
            with self.subTest(name=name):
                self.check_worker(name)

    def check_worker(self, name):
        args = ["--mode", "nano_probe_large_angle", f"--{name}-large-angle"]
        for extra, n, seed in (([], 524288, 98731), (["--count", "65536", "--seed", "761"], 65536, 761)):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "trial"
                with (patch.object(sys, "argv", ["illumination", str(output), *args, *extra]),
                      patch.object(illumination, "limit_worker"),
                      patch("tools.nanoprobe_total_field.large_angle_aperture.validate") as validate):
                    illumination.main()
                validate.assert_called_once_with(
                    bundled_root() / f"docs/nanoprobe/data/large_angle_{name}/proposal.json",
                    output / "nano_probe_large_angle", output / "gun.npz",
                    count=n, seed=seed, diameter=200., profile=self.profile)
        others = [[f"--{key}-large-angle"] for key in ("coil", "geometric", "outer", "objective") if key != name]
        for extra in (*others, ["--mode", "micro_probe"], ["--coupled"],
                      ["--current", "OL=1"], ["--aperture-um", "2"], ["--focus-lens", "OL"]):
            with (self.subTest(extra=extra), patch.object(sys, "argv", ["illumination", "unused", *args, *extra]),
                  patch.object(illumination, "run") as run, contextlib.redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit)):
                illumination.main()
            run.assert_not_called()

    def test_outer_readout_identifies_newer_plan_and_integrates_only_current_fractions(self):
        plan = dict(mode="nano_probe_large_angle", cc_correction={}, geometric_correction={}, outer_correction={},
                    objective_field=dict(schema="objective-coil-fem-v1"))
        metrics = dict(sample=200, rms_radius_nm=.1, d95_nm=.46, alpha95_mrad=34.8, effective_rays=100.)
        wave = dict(d50_nm=.05, d95_nm=.35, modes=7, sample_pA=250., outside_05_fraction=.03,
                    outside_10_fraction=.012, third_harmonic_fraction=.015)
        result = dict(illumination=plan, geometric_probe=metrics, wave_probe=wave)
        summary = _probe_summary(result)
        self.assertIn("experimental C83, C90 and outer current correction", summary)
        self.assertIn("Experimental C83, C90 and outer current. See geometric_wave.py", summary)
        self.assertNotIn("Cc and sidelobe", summary)
        self.assertIn("r > 0.25 nm 3.00% (7.5 pA)", summary)
        self.assertIn("r > 0.50 nm 1.20% (3 pA)", summary)
        wave["tails"] = {"0.75": dict(current_pA=2.2, peak_pA_nm2=1.6),
                         "1.00": dict(current_pA=1.5, peak_pA_nm2=.825)}
        result["outer_terms"] = {"C83": dict(value_nm=60.e9), "C90": dict(value_nm=-1800.e9)}
        expanded = _probe_summary(result)
        self.assertIn("r > 0.75 nm 2.2 pA", expanded)
        self.assertIn("r > 1.00 nm 1.5 pA   peak 0.825 pA/nm²", expanded)
        self.assertIn("C83 60 m", expanded)
        self.assertIn("C90 -1800 m", expanded)
        self.assertIn("Normalized third harmonic 1.50%", summary)
        self.assertNotIn("3.75 pA", summary)
        del wave["sample_pA"]
        self.assertNotIn("(3 pA)", _probe_summary(result))

    def test_trace_identifies_coils_and_distinguishes_ampere_turns_from_series_current(self):
        plan = dict(mode="nano_probe_large_angle", lenses_A={"OL": -20.}, cc_correction={},
                    objective_field=dict(schema="objective-coil-fem-v1", coil_at=[900., -850.]))
        metrics = dict(sample=200, rms_radius_nm=.1, d95_nm=.46, alpha95_mrad=34.8, effective_rays=100.)
        result = dict(illumination=plan, geometric_probe=metrics, wave_probe=dict(d50_nm=.08, d95_nm=.4, modes=7))
        summary = _probe_summary(result)
        self.assertIn("experimental objective coil FEM correction", summary)
        self.assertIn("Experimental objective coil FEM. See objective_wave.py", summary)
        tooltip = _trial_excitation(plan)
        for label in ("OL  -20", "A·turns", "Coil 1  +900", "Coil 2  -850"):
            self.assertIn(label, tooltip)
        plan["geometric_correction"] = {}
        summary = _probe_summary(result)
        self.assertIn("experimental higher-order geometry correction", summary)
        self.assertIn("Experimental higher-order geometry. See geometric_wave.py", summary)
        self.assertNotIn("Cc and sidelobe", summary)
        self.assertEqual(_trial_excitation(plan), tooltip)
        del plan["geometric_correction"]
        plan["objective_field"] = {"schema": "objective-gap-wall-v2"}
        self.assertNotIn("coil FEM", _probe_summary(result))
        self.assertEqual(_trial_excitation(plan), "Trial lens currents (A)\nOL  -20")
