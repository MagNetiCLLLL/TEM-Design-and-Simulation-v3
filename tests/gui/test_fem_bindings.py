"""Trace FEM controls up to the worker inputs without starting a solver."""

import json
from pathlib import Path
import runpy
import sys
from tempfile import TemporaryDirectory
import tomllib
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np
from PySide6.QtCore import QProcess, Qt
from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui import fem_excitation_dialog as excitation
from temsim.gui import joint_fem_page as page
from temsim.paths import bundled_root, project_root


class FEMBindingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.scripts = bundled_root() / "tools/nanoprobe_total_field"
        with patch.object(sys, "path", [str(cls.scripts), *sys.path]):
            from tools.nanoprobe_total_field import rebuild
        cls.worker = rebuild

    def setUp(self):
        folder = self.enterContext(TemporaryDirectory())
        self.selected = Path(folder) / "working-point.json"
        self.profile = load_profile(default_fem_profile())
        self.selected.write_text(json.dumps(self.profile), encoding="utf-8")

    def dialog(self):
        dialog = excitation.FEMExcitationDialog(self.profile, profile_path=self.selected)
        self.addCleanup(dialog.close)
        return dialog

    def test_drives_and_apertures_reach_worker(self):
        dialog = self.dialog()
        target = dict(c1_aperture_um=500., c2_aperture_um=75., c3_aperture_um=850.)
        for key, value in target.items():
            dialog.openings[key].setText(str(value))
        dialog.gun_lens.setText("0.825")
        currents = dict(self.profile["current_A"])
        for i in range(dialog.currents.rowCount()):
            key = dialog.currents.item(i, 0).text()
            control = dialog.currents.item(i, 1)
            if key.startswith(("entrance", "ac/")):
                self.assertFalse(control.flags() & Qt.ItemIsEditable)
            else:
                currents[key] = -1.1 if key.startswith("objective_lens/") else (-1)**i*(i+1)/10
                control.setText(str(currents[key]))
        dialog.accept()
        self.assertEqual(dialog.settings, dict(target, current_A=currents, gun_lens_voltage_kv=.825))
        work = self.selected.parent / "work"
        with patch.object(self.worker.subprocess, "run") as run:
            self.worker.rebuild(work, self.selected, dialog.settings, prepare_only=True)
        drives = load_profile(work / "excitation.json")
        self.assertEqual(drives["static_currents_A"], currents)
        self.assertEqual(drives["gun_lens_voltage_kv"], .825)
        args = run.call_args.args[0]
        self.assertEqual(Path(args[1]).name, "electric.py")
        for key, value in target.items():
            self.assertEqual(drives[key.replace("_um", "_diameter_um")], value)
            self.assertEqual(float(args[args.index("--" + key.replace("_", "-")) + 1]), value)
        self.assertEqual(load_profile(self.selected), self.profile)

    def test_solver_boundary_units_are_radii_in_metres_and_tip_relative_volts(self):
        from tools.nanoprobe_total_field.gun_shield_electric import install_current_electrodes

        # The standalone common module configures worker resource limits on import.
        # Supply its data directly and skip numerical meshing and the field solve.
        root = project_root()
        with (root / "configs/physics/nanoprobe_total_field.toml").open("rb") as stream:
            common = SimpleNamespace(ROOT=root, read=load_profile, DEFAULTS=tomllib.load(stream),
                                     BASE_PROFILE=self.selected)
        with (patch.dict(sys.modules, common=common),
              patch("temsim.physics.continuous_gun_field.mesh_axes", return_value=(np.zeros(1), np.zeros(1)))):
            electric = runpy.run_path(str(self.scripts / "electric.py"))
            request, _, _ = electric["base_request_and_axes"](
                dict(c1_aperture_um=500., c2_aperture_um=75., c3_aperture_um=850.))
        install_current_electrodes(request, gun_lens_voltage_kv=.825)
        rings = {r["key"]: r for r in request["rings"]}
        self.assertAlmostEqual(rings["C1_aperture"]["inner_m"], .000250)
        self.assertAlmostEqual(rings["condenser_aperture_2"]["inner_m"], .0000375)
        self.assertAlmostEqual(rings["condenser_aperture_3"]["inner_m"], .000425)
        self.assertAlmostEqual(rings["electrostatic_lens"]["potential_rise_v"], 825.)

    def test_relay_uses_selected_folder_and_preserves_electrode_edits(self):
        self.assertFalse(self.dialog().trial_button.isEnabled())
        trial = load_profile(default_fem_profile().with_name("relay-trial.json"))
        trial["current_A"]["probe_tl12_lens"] = -77.
        path = self.selected.with_name("relay-trial.json")
        path.write_text(json.dumps(trial), encoding="utf-8")
        dialog = self.dialog()
        self.assertTrue(dialog.trial_button.isEnabled())
        old = dialog.gun_lens.text()
        dialog.gun_lens.setText("0.85")
        dialog.trial_button.click()
        self.assertIn("Existing edits retained", dialog.error.text())
        dialog.gun_lens.setText(old)
        dialog.trial_button.click()
        dialog.accept()
        expected = {**self.profile["current_A"], **trial["current_A"]}
        self.assertEqual(dialog.settings["current_A"], expected)
        for name in ("gun_lens_voltage_kv", "c2_aperture_um"):
            mixed = dict(trial, **{name: .5})
            with self.assertRaisesRegex(ValueError, "original gun voltage"):
                self.worker.prepare_drives(self.profile, mixed)
            path.write_text(json.dumps(mixed), encoding="utf-8")
            self.assertFalse(self.dialog().trial_button.isEnabled())

    def test_invalid_inputs_do_not_request_a_solve(self):
        dialog = self.dialog()
        for control, bad in ((dialog.gun_lens, "-1"), (dialog.aperture, "0"),
                             (dialog.openings["c2_aperture_um"], "1e9"),
                             (dialog.openings["c3_aperture_um"], "nan"),
                             (dialog.currents.item(0, 1), "inf")):
            initial = control.text()
            control.setText(bad)
            dialog.accept()
            self.assertIsNone(dialog.settings)
            self.assertTrue(dialog.error.text())
            control.setText(initial)
        for key in ("ac/0/x", "entrance0x"):
            with self.assertRaisesRegex(ValueError, "zero saddle-coil current"):
                self.worker.prepare_drives(self.profile, {"current_A": {key: 1.}})

    def test_external_instrument_does_not_relocate_workers_or_reset_selection(self):
        ui = Mock(profile=self.profile, total_field_manifest=self.selected)
        ui.process.state.return_value = QProcess.NotRunning
        ui.retrace.isEnabled.return_value = True
        settings = {"gun_lens_voltage_kv": .725}
        with (patch.dict("os.environ", {"TEMSIM_V3_ROOT": str(self.selected.parent)}),
              patch.object(page, "application_cache_root", side_effect=lambda name: self.selected.parent / name),
              patch.object(excitation, "FEMExcitationDialog") as factory):
            factory.return_value.settings = settings
            factory.return_value.exec.return_value = True
            page.JointFEMPage._rebuild(ui)
            factory.assert_called_once_with(self.profile, ui, profile_path=self.selected)
            page.JointFEMPage._replay(ui)
        build, replay = [call.args[1] for call in ui.process.start.call_args_list]
        self.assertEqual(Path(build[0]), self.scripts / "rebuild.py")
        self.assertEqual(Path(replay[0]), self.scripts / "replay.py")
        self.assertEqual(load_profile(build[build.index("--settings") + 1]), settings)
        for args in (build, replay):
            self.assertEqual(Path(args[args.index("--profile") + 1]), self.selected)
