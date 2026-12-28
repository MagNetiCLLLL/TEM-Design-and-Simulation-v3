"""Experimental FEM objective selection, fixed settings and wave readout."""
import contextlib
import io
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui.illumination_controls import FEMIlluminationDialog, wave_probe_summary
from temsim.gui.joint_fem_page import _probe_summary
from temsim.paths import bundled_root
from tools.nanoprobe_total_field import illumination


class ObjectiveLargeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.path = default_fem_profile()
        cls.profile = load_profile(cls.path)

    def dialog(self, mode="nano_probe_large_angle"):
        ui = FEMIlluminationDialog(mode, self.profile, self.path)
        self.addCleanup(ui.close)
        return ui

    def test_only_large_angle_offers_the_design_and_matching_baseline(self):
        def profile(path):
            if path.parent.name == "large_angle_objective":
                return {"foil_diameter_um": 2.875}
            return load_profile(path)

        with patch("temsim.fem.profiles.load_profile", side_effect=profile):
            ui = self.dialog()
        initial = ui.arguments()
        self.assertEqual(ui.count.findText("524288"), -1)
        ui.design.setCurrentIndex(ui.design.findData("objective_large"))
        self.assertEqual(ui.design.currentText(), "Experimental · Objective field design · 200 µm C1")
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe_large_angle", "--objective-large-angle",
                                          "--count", "524288", "--seed", "98731"])
        for label in ("2.875 µm C2 insert", "524,288", "98731", "35 mrad", "5 column crossovers",
                      "7 energy channels", "objective_wave.py", "32 and 64"):
            self.assertIn(label, ui.note.text())
        for widget in (ui.focus, ui.large_correction, ui.aperture, ui.c1, ui.c2, ui.spot, ui.second, ui.angle):
            self.assertFalse(ui.layout().isRowVisible(widget))
        ui.design.setCurrentIndex(ui.design.findData("flux_large"))
        self.assertEqual(ui.arguments()[2:], ["--flux-large-angle", "--count", "262144", "--seed", "69847"])
        ui.count.setCurrentText("524288")
        ui.seed.setValue(98731)
        self.assertEqual(ui.arguments()[3:], ["--count", "524288", "--seed", "98731"])
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertEqual(ui.arguments(), initial)
        self.assertEqual(ui.count.findText("524288"), -1)
        for mode in ("nano_probe", "micro_probe"):
            other = self.dialog(mode)
            self.assertEqual(other.design.findData("objective_large"), -1)
            self.assertEqual(other.count.findText("524288"), -1)

    def test_worker_selects_objective_proposal_and_allows_launch_overrides(self):
        args = ["--mode", "nano_probe_large_angle", "--objective-large-angle"]
        for extra, count, seed in (([], 524288, 98731), (["--count", "262144", "--seed", "69847"], 262144, 69847)):
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "trial"
                with (patch.object(sys, "argv", ["illumination", str(output), *args, *extra]),
                      patch.object(illumination, "limit_worker"),
                      patch("tools.nanoprobe_total_field.large_angle_aperture.validate") as validate):
                    illumination.main()
                validate.assert_called_once_with(
                    bundled_root() / "docs/nanoprobe/data/large_angle_objective/proposal.json",
                    output / "nano_probe_large_angle", output / "gun.npz",
                    count=count, seed=seed, diameter=200., profile=self.profile)

    def test_worker_rejects_incompatible_optics(self):
        args = ["illumination", "unused", "--mode", "nano_probe_large_angle", "--objective-large-angle"]
        for extra in (["--flux-large-angle"], ["--coupled"], ["--aperture-um", "2.5"],
                      ["--current", "OL=3"], ["--focus-lens", "OL"], ["--mode", "micro_probe"]):
            with (self.subTest(extra=extra), patch.object(sys, "argv", args+extra),
                  patch.object(illumination, "run"), contextlib.redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit)):
                illumination.main()

    def test_wave_channel_count_comes_from_the_completed_trace(self):
        plan = dict(mode="nano_probe_large_angle", objective_field={}, cc_correction=dict(preserve_current=True))
        wave = dict(d50_nm=.16, d95_nm=.55, modes=7, outside_10_fraction=.019)
        metrics = dict(sample=200, rms_radius_nm=.12, d95_nm=.46, alpha95_mrad=34.8, effective_rays=100.)
        result = dict(illumination=plan, geometric_probe=metrics, wave_probe=wave)
        summary = _probe_summary(result)
        for label in ("experimental objective field correction", "7 energy channels", "objective_wave.py",
                      "Far tail outside 1 nm diameter 1.90%"):
            self.assertIn(label, summary)
        wave["modes"] = 32
        self.assertIn("32 energy channels", wave_probe_summary(result))
        del plan["objective_field"]
        self.assertNotIn("objective_wave.py", _probe_summary(result))
        self.assertIn("current-preserving Cc", _probe_summary(result))
