"""Match the fixed FEM Large Angle GUI and worker without running a column trace."""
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
from temsim.paths import bundled_root
from tools.nanoprobe_total_field import illumination


class FluxLargeTests(unittest.TestCase):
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

    def test_fixed_optics_and_matching_population_options(self):
        def profile(path):
            if path.parent.name == "large_angle_flux":
                return {"foil_diameter_um": 3.125}
            return load_profile(path)

        with patch("temsim.fem.profiles.load_profile", side_effect=profile):
            ui = self.dialog()
        initial = ui.arguments()
        self.assertEqual(ui.count.findText("262144"), -1)
        ui.design.setCurrentIndex(ui.design.findData("flux_large"))
        self.assertEqual(ui.design.currentText(), "Installed · Current-preserving Cc correction · 200 µm C1")
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe_large_angle", "--flux-large-angle",
                                          "--count", "262144", "--seed", "69847"])
        for label in ("3.125 µm C2 insert", "262,144", "69847", "35 mrad", "5 column crossovers"):
            self.assertIn(label, ui.note.text())
        for widget in (ui.focus, ui.large_correction, ui.aperture, ui.c1, ui.c2, ui.spot, ui.second, ui.angle):
            self.assertFalse(ui.layout().isRowVisible(widget))
        ui.design.setCurrentIndex(ui.design.findData("cc_large"))
        self.assertEqual(ui.arguments()[2:], ["--cc-large-angle", "--count", "131072", "--seed", "43153"])
        ui.count.setCurrentText("262144")
        ui.seed.setValue(69847)
        self.assertEqual(ui.arguments()[3:], ["--count", "262144", "--seed", "69847"])
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertEqual(ui.arguments(), initial)
        self.assertEqual(ui.count.findText("262144"), -1)
        for mode in ("nano_probe", "micro_probe"):
            other = self.dialog(mode)
            self.assertEqual(other.design.findData("flux_large"), -1)
            self.assertEqual(other.count.findText("262144"), -1)

    def test_worker_selects_fixed_plan_and_respects_launch_overrides(self):
        cases = [([], 262144, 69847), (["--count", "131072", "--seed", "43153"], 131072, 43153)]
        for extra, count, seed in cases:
            with tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "new"
                args = ["illumination", str(output), "--mode", "nano_probe_large_angle", "--flux-large-angle"]
                with (patch.object(sys, "argv", args+extra), patch.object(illumination, "limit_worker"),
                      patch("tools.nanoprobe_total_field.large_angle_aperture.validate") as validate):
                    illumination.main()
                validate.assert_called_once_with(
                    bundled_root() / "docs/nanoprobe/data/large_angle_flux/proposal.json",
                    output / "nano_probe_large_angle", output / "gun.npz",
                    count=count, seed=seed, diameter=200., profile=self.profile)

    def test_worker_rejects_mixed_modes_and_optical_overrides(self):
        args = ["illumination", "unused", "--mode", "nano_probe_large_angle", "--flux-large-angle"]
        for extra in (["--cc-large-angle"], ["--coupled"], ["--aperture-um", "2.5"],
                      ["--current", "C2=100"], ["--focus-lens", "OL"], ["--mode", "micro_probe"]):
            with (self.subTest(extra=extra), patch.object(sys, "argv", args+extra),
                  patch.object(illumination, "run"), contextlib.redirect_stderr(io.StringIO()),
                  self.assertRaises(SystemExit)):
                illumination.main()
