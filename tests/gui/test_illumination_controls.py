"""The same actions should stay bound to the displayed method and reference."""
import unittest
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui.fem_si110 import Si110Dialog
from temsim.gui.illumination_controls import FEMIlluminationDialog, IlluminationBar, editable_report
from temsim.gui.single_electron_panel import SingleElectronPanel


class IlluminationControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.path = default_fem_profile()
        cls.profile = load_profile(cls.path)

    def test_display_method_and_pending_mode(self):
        bar = IlluminationBar()
        self.addCleanup(bar.close)
        choices = []
        bar.apply_requested.connect(choices.append)
        with patch("temsim.gui.illumination_controls.condenser_mode_key", return_value="nano_probe"):
            state = SimpleNamespace(simulation_mode="ideal_thin")
            bar.sync(state)
            self.assertEqual(bar.method.currentData(), "thin")
            bar.mode.setCurrentIndex(bar.mode.findData("micro_probe"))
            bar.sync(state)
            bar.apply.click()
            self.assertEqual(choices, ["micro_probe"])
            state.simulation_mode, state.round_lens_field_model = "unified", "copper_coil"
            bar.sync(state)
            self.assertEqual((bar.method.currentData(), bar.mode.currentData()), ("coil", "nano_probe"))
            bar.sync(state, "nano_probe_large_angle")
            self.assertEqual((bar.method.currentData(), bar.mode.currentData()),
                             ("hard_edge_lens_fem", "nano_probe_large_angle"))

    def test_editable_methods_share_weighted_units_and_skip_incomplete_sections(self):
        x = np.array([[-2., 2.], [-1., 1.]])*1.e-9
        branch = SimpleNamespace(x=x, y=x*0., tx=x*1.e6, ty=x*0., z=np.array([0., 1.]),
                                 alive=np.array([True, True]), ray_weight=np.full(2, .5))
        simulation = SimpleNamespace(incident=branch, metrics={})
        state = SimpleNamespace(sample=SimpleNamespace(upper_surface_z_mm=1.),
                                electron_gun=SimpleNamespace(ray_count=2))
        result = SimpleNamespace(state_snapshot=state, simulation=simulation)
        with (patch("temsim.gui.illumination_controls.condenser_mode_key", return_value="nano_probe"),
              patch("temsim.optics.relative_crossovers.branch_relative_crossover_report", return_value={}),
              patch("temsim.detector.stem_signal.source_current_pa", return_value=12.)):
            metrics = editable_report(result)[-1]
            self.assertAlmostEqual(metrics["sample_pA"], 12.)
            self.assertAlmostEqual(metrics["rms_radius_nm"], 1.)
            self.assertAlmostEqual(metrics["d95_nm"], 2.)
            self.assertAlmostEqual(metrics["alpha95_mrad"], 1., places=5)
            simulation.metrics["section_sample_reference_reached"] = False
            self.assertEqual(editable_report(result)[-1], {})

    def test_trial_worker_settings_remain_separate(self):
        dialog = FEMIlluminationDialog("nano_probe_large_angle", self.profile, self.path)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.design.currentData(), "coupled")
        dialog.design.setCurrentIndex(dialog.design.findData("split"))
        args = dialog.arguments()
        for key, value in (("--spot-mm", "550.0"), ("--angle-mrad", "36.0"),
                           ("--aperture-um", "35.0"), ("--focus-lens", "C3")):
            self.assertEqual(args[args.index(key)+1], value)
        self.assertIn("--relay", args)
        self.assertIn("--split", args)
        dialog.design.setCurrentIndex(0)
        dialog.override.setChecked(True)
        dialog.c1.setValue(-10.5)
        self.assertIn("C1=-10.5", dialog.arguments())
        self.assertFalse({"--relay", "--focus-lens", "--split", "--angle-mrad"}.intersection(dialog.arguments()))
        alternate = self.profile | {"solution_sha256": "different"}
        ui = FEMIlluminationDialog("nano_probe", alternate, self.path)
        self.addCleanup(ui.close)
        self.assertIsNone(ui.relay)
        self.assertEqual(ui.design.findData("relay"), -1)

    def test_installed_pair_targets_follow_the_mode_and_original_gap(self):
        from temsim.fem.coupled_condenser import coupled_defaults
        for mode in ("nano_probe", "nano_probe_large_angle", "micro_probe"):
            with self.subTest(mode=mode):
                ui = FEMIlluminationDialog(mode, self.profile, self.path)
                self.addCleanup(ui.close)
                default = {"nano_probe": "split_return", "micro_probe": "tem_b"}.get(mode, "coupled")
                self.assertEqual(ui.design.currentData(), default)
                ui.design.setCurrentIndex(ui.design.findData("coupled"))
                spot, second, gain, aperture = coupled_defaults(mode)
                args = ui.arguments()
                self.assertIn("--coupled", args)
                self.assertFalse({"--relay", "--split", "--manual", "--angle-mrad", "--current"}.intersection(args))
                self.assertEqual(float(args[args.index("--spot-mm")+1]), spot)
                self.assertEqual(float(args[args.index("--aperture-um")+1]), aperture)
                self.assertFalse(ui.c1.isEnabled() or ui.c2.isEnabled() or ui.angle.isEnabled())
                self.assertIn("shared gap", ui.note.text())
                if second is None:
                    self.assertNotIn("--second-mm", args)
                    self.assertFalse(ui.second.isEnabled())
                    self.assertEqual(float(args[args.index("--foil-gain")+1]), gain)
                    ui.gain.setValue(4.3168)
                    self.assertIn("4.3168", ui.arguments())
                else:
                    self.assertNotIn("--foil-gain", args)
                    self.assertFalse(ui.gain.isEnabled())
                    self.assertEqual(float(args[args.index("--second-mm")+1]), second)
                    ui.second.setValue(second+.125)
                    self.assertIn(str(second+.125), ui.arguments())
                if mode != "micro_probe":
                    expected = "OL" if mode == "nano_probe_large_angle" else "C3"
                    self.assertEqual(args[args.index("--focus-lens")+1], expected)
                    ui.focus.setCurrentIndex(0)
                    self.assertNotIn("--focus-lens", ui.arguments())
                ui.design.setCurrentIndex(ui.design.findData("split"))
                self.assertNotIn("--coupled", ui.arguments())
                self.assertNotIn("--foil-gain", ui.arguments())
                self.assertNotIn("--second-mm", ui.arguments())
                ui.design.setCurrentIndex(ui.design.findData("coupled"))
                self.assertEqual(ui.arguments(), args)

    def test_large_correction_switch_only_applies_to_the_coordinated_large_angle_relay(self):
        for mode in ("nano_probe", "micro_probe", "nano_probe_large_angle"):
            ui = FEMIlluminationDialog(mode, self.profile, self.path)
            self.addCleanup(ui.close)
            ui.design.setCurrentIndex(ui.design.findData("coupled"))
            applicable = mode == "nano_probe_large_angle"
            self.assertEqual(ui.layout().isRowVisible(ui.large_correction), applicable)
            self.assertEqual(ui.large_correction.isEnabled(), applicable)
            default = ui.arguments()
            self.assertNotIn("--baseline-large-angle", default)
            if applicable:
                self.assertTrue(ui.large_correction.isChecked())
                self.assertEqual(ui.focus.currentData(), "OL")
                for label in ("multipole currents", "35 mrad", "5 column crossovers"):
                    self.assertIn(label, ui.note.text())
            ui.large_correction.setChecked(False)
            baseline = ui.arguments()
            if applicable:
                self.assertIn("original Large Angle relay", ui.note.text())
                baseline.remove("--baseline-large-angle")
            self.assertEqual(baseline, default)
            for choice in ("split", "installed"):
                ui.design.setCurrentIndex(ui.design.findData(choice))
                self.assertFalse(ui.layout().isRowVisible(ui.large_correction))
                self.assertFalse(ui.large_correction.isEnabled())
                self.assertNotIn("--baseline-large-angle", ui.arguments())

    def test_large_summary_tracks_the_selected_mode_and_the_recorded_correction(self):
        from temsim.gui.joint_fem_page import _probe_summary
        metrics = dict(sample=50, rms_radius_nm=.3, d95_nm=1.25, alpha95_mrad=35.1, effective_rays=42.)
        plan = dict(mode="nano_probe_large_angle", large_angle_correction=dict(schema="example"))
        def report(offset):
            return dict(relay_diagnostics=dict(positions=dict(downstream_output=dict(waist_offset_mm=[offset]))))
        large = report(-5.)
        large.update(intervals={k: dict(waist_z_mm=[k]) for k in range(5)}, status="PASS")
        result = dict(geometric_probe=metrics, illumination=plan, relative_crossovers=report(66.),
                      large_angle_crossovers=large)
        label = _probe_summary(result)
        for text in ("correction applied", "α95 35.1 mrad", "5 of 5", "PASS", "DP12 -5.00 mm"):
            self.assertIn(text, label)
        self.assertNotIn("DP12 +66.00 mm", label)
        for inherited in (True, False):
            high = dict(plan, higher_order_correction={}, seed=19271, c1_diameter_um=200., foil_diameter_um=13.)
            if not inherited:
                del high["large_angle_correction"]
            label = _probe_summary(dict(result, illumination=high))
            for text in ("higher-order", "C1 200 µm", "C2 13 µm", "seed 19271", "5 of 5", "PASS"):
                self.assertIn(text, label)
            self.assertEqual(label.count("correction applied"), 1)
        del plan["large_angle_correction"]
        large["intervals"][4]["waist_z_mm"] = []
        large["status"] = "UNRESOLVED"
        label = _probe_summary(result)
        self.assertNotIn("correction applied", label)
        self.assertIn("4 of 5", label)
        self.assertIn("UNRESOLVED", label)
        del result["large_angle_crossovers"]
        self.assertIn("count unavailable", _probe_summary(result))
        self.assertNotIn("DP12", _probe_summary(result))
        plan["mode"] = "micro_probe"
        self.assertNotIn("DP12", _probe_summary(result))

    def test_signed_c1_c2_drives_are_individually_optional(self):
        ui = FEMIlluminationDialog("nano_probe", self.profile, self.path)
        self.addCleanup(ui.close)
        ui.design.setCurrentIndex(ui.design.findData("installed"))
        self.assertNotIn("--current", ui.arguments())
        ui.c2_override.setChecked(True)
        ui.c2.setValue(1234.5678901)
        self.assertEqual(ui.arguments()[-2:], ["--current", "C2=1234.5678901"])
        ui.override.setChecked(True)
        ui.c1.setValue(-2100.55)
        pair = ["--current", "C1=-2100.55", "--current", "C2=1234.5678901"]
        self.assertEqual(ui.arguments()[-4:], pair)
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertNotIn("--current", ui.arguments())
        ui.references.click()
        ui.design.setCurrentIndex(ui.design.findData("relay"))
        args = ui.arguments()
        self.assertEqual(args[args.index("--current"):args.index("--relay")], pair)
        ui.c2_override.setChecked(False)
        self.assertNotIn("C2=1234.5678901", ui.arguments())

    def test_fixed_large_replay_keeps_the_fitted_apertures_and_currents(self):
        ui = FEMIlluminationDialog("nano_probe_large_angle", self.profile, self.path)
        self.addCleanup(ui.close)
        default = ui.arguments()
        ui.design.setCurrentIndex(ui.design.findData("fixed_large"))
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe_large_angle", "--fixed-large-angle",
                                          "--count", "16384", "--seed", "8107"])
        self.assertFalse(ui.focus.isEnabled())
        self.assertIn("200 µm", ui.note.text())
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertEqual(ui.arguments(), default)

    def test_higher_order_fixed_replay_and_matched_launches(self):
        for mode in ("nano_probe", "micro_probe"):
            other = FEMIlluminationDialog(mode, self.profile, self.path)
            self.addCleanup(other.close)
            self.assertEqual(other.design.findData("high_order_large"), -1)
            other.design.setCurrentIndex(other.design.findData("installed"))
            self.assertFalse(other.seed.isEnabled())
            self.assertNotIn("--seed", other.arguments())
        ui = FEMIlluminationDialog("nano_probe_large_angle", self.profile, self.path)
        self.addCleanup(ui.close)
        ui.count.setCurrentText("1024")
        default = ui.arguments()
        ui.design.setCurrentIndex(ui.design.findData("high_order_large"))
        initial = ["--mode", "nano_probe_large_angle", "--higher-order-large-angle",
                   "--count", "65536", "--seed", "19271"]
        self.assertEqual(ui.arguments(), initial)
        for widget in (ui.focus, ui.large_correction, ui.aperture, ui.c1, ui.c2):
            self.assertFalse(ui.layout().isRowVisible(widget))
        for text in ("higher-order", "200 µm", "13 µm", "65,536", "19271"):
            self.assertIn(text, ui.note.text())
        ui.design.setCurrentIndex(ui.design.findData("fixed_large"))
        self.assertEqual(ui.arguments()[-3:], ["16384", "--seed", "8107"])
        ui.count.setCurrentText("65536")
        ui.seed.setValue(19271)
        self.assertEqual(ui.arguments()[3:], initial[3:])
        ui.design.setCurrentIndex(ui.design.findData("high_order_large"))
        self.assertEqual(ui.arguments(), initial)
        ui.count.setCurrentText("100000")
        ui.seed.setValue(77)
        self.assertEqual(ui.arguments()[-3:], ["100000", "--seed", "77"])
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertFalse(ui.layout().isRowVisible(ui.seed))
        self.assertEqual(ui.arguments(), default)

    def test_threefold_replay_is_separate_and_keeps_fixed_optics(self):
        for mode in ("nano_probe", "micro_probe"):
            other = FEMIlluminationDialog(mode, self.profile, self.path)
            self.addCleanup(other.close)
            self.assertEqual(other.design.findData("achromatic_large"), -1)
        ui = FEMIlluminationDialog("nano_probe_large_angle", self.profile, self.path)
        self.addCleanup(ui.close)
        default = ui.arguments()
        ui.design.setCurrentIndex(ui.design.findData("achromatic_large"))
        self.assertEqual(ui.design.currentText(), "Installed · threefold and chromatic correction · 200 µm C1")
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe_large_angle", "--threefold-large-angle",
                                          "--count", "65536", "--seed", "19271"])
        for widget in (ui.focus, ui.large_correction, ui.aperture, ui.c1, ui.c2, ui.spot, ui.second, ui.angle):
            self.assertFalse(ui.layout().isRowVisible(widget))
        for text in ("threefold and chromatic", "200 µm", "4 µm", "No refocusing"):
            self.assertIn(text, ui.note.text())
        ui.count.setCurrentText("32768")
        ui.seed.setValue(27361)
        self.assertEqual(ui.arguments()[-3:], ["32768", "--seed", "27361"])
        ui.design.setCurrentIndex(ui.design.findData("high_order_large"))
        self.assertEqual(ui.arguments()[2:], ["--higher-order-large-angle", "--count", "65536", "--seed", "19271"])
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertEqual(ui.arguments(), default)

    def test_cc_fixed_replay_and_larger_matched_populations(self):
        for mode in ("nano_probe", "micro_probe"):
            other = FEMIlluminationDialog(mode, self.profile, self.path)
            self.addCleanup(other.close)
            self.assertEqual(other.design.findData("cc_large"), -1)
            self.assertEqual(other.count.findText("131072"), -1)
        ui = FEMIlluminationDialog("nano_probe_large_angle", self.profile, self.path)
        self.addCleanup(ui.close)
        default = ui.arguments()
        ui.design.setCurrentIndex(ui.design.findData("cc_large"))
        self.assertEqual(ui.design.currentText(), "Installed · Cc and sidelobe correction · 200 µm C1")
        self.assertEqual(ui.arguments(), ["--mode", "nano_probe_large_angle", "--cc-large-angle",
                                          "--count", "131072", "--seed", "43153"])
        for widget in (ui.focus, ui.large_correction, ui.aperture, ui.c1, ui.c2, ui.spot, ui.second, ui.angle):
            self.assertFalse(ui.layout().isRowVisible(widget))
        for text in ("Cc and sidelobe correction", "200 µm", "2.85 µm C2 insert", "131,072", "43153"):
            self.assertIn(text, ui.note.text())
        for choice in ("fixed_large", "high_order_large", "achromatic_large", "cc_large"):
            ui.design.setCurrentIndex(ui.design.findData(choice))
            ui.count.setCurrentText("131072")
            ui.seed.setValue(43153)
            self.assertEqual(ui.arguments()[3:], ["--count", "131072", "--seed", "43153"])
            self.assertEqual(sum(ui.count.itemText(i) == "131072" for i in range(ui.count.count())), 1)
        ui.design.setCurrentIndex(ui.design.findData("coupled"))
        self.assertEqual(ui.arguments(), default)
        self.assertEqual(ui.count.findText("131072"), -1)

    def test_cc_summary_shows_measured_wave_fractions_when_available(self):
        from temsim.gui.illumination_controls import BeamReport, fem_report
        from temsim.gui.joint_fem_page import _probe_summary
        metrics = dict(sample=800, rms_radius_nm=.14, d95_nm=.6, alpha95_mrad=34.8, effective_rays=500.)
        plan = dict(mode="nano_probe_large_angle", cc_correction={}, threefold_correction={},
                    c1_diameter_um=200., foil_diameter_um=3.2, seed=43153)
        wave = dict(d50_nm=.2, d95_nm=.7)
        result = dict(geometric_probe=metrics, illumination=plan, wave_probe=wave)
        self.assertNotIn("Halo outside", _probe_summary(result))
        wave["outside_05_fraction"] = 0.
        self.assertIn("Halo outside 0.5 nm diameter 0.00%", _probe_summary(result))
        self.assertNotIn("Normalized third harmonic", _probe_summary(result))
        wave.update(outside_05_fraction=.125, third_harmonic_fraction=.093)
        result["fixed_exit_cc"] = dict(cc_mm=2.25434)
        summary = _probe_summary(result)
        self.assertIn("Cc and sidelobe correction applied", summary)
        self.assertEqual(summary.count("correction applied"), 1)
        self.assertIn("C2 3.2 µm", summary)
        with patch("temsim.gui.illumination_controls.QThreadPool"):
            dialog = BeamReport("hard_edge_lens_fem", result)
        self.addCleanup(dialog.close)
        dialog.show_data(fem_report(result), "")
        for label in ("Halo outside 0.5 nm diameter 12.50%", "Normalized third harmonic 9.30%",
                      "Fixed gun-exit Cc 2.2543 mm"):
            self.assertIn(label, dialog.metrics.text())
            self.assertIn(label, summary)

    def test_wave_readout_is_separate_from_geometric_landing_width(self):
        from temsim.gui.illumination_controls import BeamReport, fem_report
        from temsim.gui.joint_fem_page import _probe_summary
        metrics = dict(sample=300, rms_radius_nm=.26, d95_nm=.91, alpha95_mrad=35., effective_rays=180.)
        plan = dict(mode="nano_probe_large_angle", threefold_correction={}, higher_order_correction={},
                    c1_diameter_um=200., foil_diameter_um=13., seed=19271)
        result = dict(geometric_probe=metrics, illumination=plan)
        self.assertNotIn("Wave optics", _probe_summary(result))
        result["wave_probe"] = dict(d50_nm=.357, d95_nm=.94, alpha95_mrad=34.88,
                                    warnings=["Multiple half-height lobes."])
        result["threefold_diagnostics"] = dict(threefold_rms_nm=.07, energy_rms_nm=.13)
        summary = _probe_summary(result)
        self.assertIn("threefold and chromatic correction applied", summary)
        self.assertNotIn("higher-order", summary)
        self.assertIn("C1 200 µm", summary)
        self.assertIn("D95 0.91 nm", summary)
        wave = "Wave optics   D50 0.357 nm   D95 0.94 nm"
        self.assertIn(wave, summary)
        with patch("temsim.gui.illumination_controls.QThreadPool"):
            dialog = BeamReport("hard_edge_lens_fem", result)
        self.addCleanup(dialog.close)
        dialog.show_data(fem_report(result), "")
        self.assertIn(wave, dialog.metrics.text())
        for value in ("34.88 mrad", "Threefold RMS 0.07 nm", "Energy-correlated RMS 0.13 nm",
                      "Multiple half-height lobes."):
            self.assertIn(value, dialog.metrics.text())
            self.assertIn(value, summary)
        self.assertIn("Geometric D95  0.91 nm", dialog.metrics.text())
        self.assertEqual(result["geometric_probe"], metrics)

    def test_coordinated_result_reports_the_solved_winding_currents(self):
        from temsim.gui.joint_fem_page import _probe_summary
        from temsim.gui.illumination_controls import _coordinated_targets
        metrics = dict(sample=100, rms_radius_nm=1., d95_nm=1., alpha95_mrad=2., effective_rays=50.)
        plan = dict(coupled=dict(condition_number=922.53, spot_mm=598.25, foil_gain=4.315),
                    lenses_A=dict(C1=1.25, C2=-2.5))
        details = _probe_summary(dict(geometric_probe=metrics, illumination=plan), shared_gap=True)
        for text in ("Coordinated C1/C2", "C1 +1.25 A", "C2 -2.5 A", "Condition number 922.5"):
            self.assertIn(text, details)
        self.assertIn("C2 foil gain 4.3150", _coordinated_targets(plan))
        plan["coupled"].update(second_mm=709., foil_gain=None, spot_mm=549.891)
        self.assertIn("First image 549.891 mm", _coordinated_targets(plan))
        self.assertIn("second image 709.000 mm", _coordinated_targets(plan))
        plan["coupled"]["achieved_mm"] = [549.89091, 708.91272]
        self.assertIn("549.8909 mm", _coordinated_targets(plan))
        self.assertIn("708.9127 mm", _coordinated_targets(plan))

    def test_microprobe_does_not_inherit_probe_focus_or_relay(self):
        dialog = FEMIlluminationDialog("micro_probe", self.profile, self.path)
        self.addCleanup(dialog.close)
        self.assertFalse(dialog.focus.isEnabled())
        self.assertFalse(dialog.zoom.isEnabled())
        self.assertEqual(dialog.design.currentData(), "tem_b")
        dialog.design.setCurrentIndex(dialog.design.findData("coupled"))
        self.assertIn("--coupled", dialog.arguments())
        self.assertFalse({"--relay", "--focus-lens", "--angle-mrad", "--split"}.intersection(dialog.arguments()))
        dialog.design.setCurrentIndex(dialog.design.findData("split"))
        self.assertIn("--split", dialog.arguments())
        self.assertFalse({"--relay", "--focus-lens", "--angle-mrad"}.intersection(dialog.arguments()))

    def test_tem_b_microprobe_keeps_parallel_launch_separate_from_trial_controls(self):
        dialog = FEMIlluminationDialog("micro_probe", self.profile, self.path)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.arguments(), ["--mode", "micro_probe", "--tem-b", "--count", "100000",
                                              "--seed", "1249"])
        self.assertIn("Parallel TEM", dialog.design.currentText())
        self.assertNotIn("30 mrad", dialog.note.text())
        for widget in (dialog.c1, dialog.c2, dialog.c3, dialog.mini):
            self.assertTrue(dialog.layout().isRowVisible(widget))
            self.assertFalse(widget.isEnabled())
        for widget in (dialog.spot, dialog.aperture, dialog.angle, dialog.focus):
            self.assertFalse(dialog.layout().isRowVisible(widget))
        dialog.design.setCurrentIndex(dialog.design.findData("coupled"))
        self.assertIn("--coupled", dialog.arguments())
        self.assertNotIn("--tem-b", dialog.arguments())
        self.assertEqual(dialog.count.currentText(), "4096")
        dialog.select_normal_trial(dict(mode="micro_probe", tem_b=True, count=16384, seed=27))
        self.assertEqual(dialog.arguments(), ["--mode", "micro_probe", "--tem-b", "--count", "16384",
                                              "--seed", "27"])
        for mode in ("nano_probe", "nano_probe_large_angle"):
            probe = FEMIlluminationDialog(mode, self.profile, self.path)
            self.addCleanup(probe.close)
            self.assertEqual(probe.design.findData("tem_b"), -1)

    def test_microprobe_keeps_explicit_trials_and_requires_compatible_b_configuration(self):
        dialog = FEMIlluminationDialog("micro_probe", self.profile, self.path)
        self.addCleanup(dialog.close)
        dialog.select_normal_trial(dict(mode="micro_probe", geometry="installed", count=1024,
                                        coupled=dict(spot_mm=550., second_mm=710.), foil_diameter_um=80.))
        self.assertEqual(dialog.design.currentData(), "coupled")
        self.assertEqual(dialog.count.currentText(), "1024")
        self.assertEqual(dialog.second.value(), 710.)
        self.assertEqual(dialog.aperture.value(), 80.)
        for choice in ("split", "installed"):
            dialog.select_normal_trial(dict(mode="micro_probe", geometry=choice))
            self.assertEqual(dialog.design.currentData(), choice)
        with patch("temsim.fem.normal_default.dual_gap_drives", side_effect=ValueError("unknown insert")):
            old = FEMIlluminationDialog("micro_probe", self.profile, self.path)
        self.addCleanup(old.close)
        self.assertEqual(old.design.currentData(), "coupled")
        self.assertEqual(old.design.findData("tem_b"), -1)

    def test_scan_defaults_and_reference_identity(self):
        dialog = Si110Dialog(self.path, self.profile)
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.arguments(), ["--variant", "neither", "--aperture-um", "60"])
        self.assertIn("two local maxima", dialog.status.text())
        dialog.variant.setCurrentIndex(dialog.variant.findData("archived"))
        self.assertIn("two local maxima", dialog.status.text())
        self.assertIn("100,000 launched", dialog.status.text())
        self.assertNotIn("Vacuum peak correction", dialog.status.text())
        self.assertEqual(dialog.arguments(), ["--archived"])
        dialog.variant.setCurrentIndex(dialog.variant.findData("both"))
        self.assertEqual(dialog.arguments(), ["--variant", "both"])
        dialog.variant.setCurrentIndex(dialog.variant.findData("installed"))
        self.assertFalse(dialog.folder.isEnabled())
        self.assertIsNone(dialog.output)

    def test_pairs_use_the_selected_trial(self):
        panel = SingleElectronPanel()
        self.addCleanup(panel.close)
        self.addCleanup(panel.shutdown)
        proposal = Path("sample") / "proposal.json"
        panel.set_illumination_trial(proposal)
        with patch.object(panel.process, "start") as start:
            panel.symmetry_button.click()
            args = start.call_args.args[1]
            self.assertEqual(args[:2], ["-m", "temsim.fem.symmetry"])
            self.assertEqual(args[-2:], ["--proposal", str(proposal)])
            self.assertFalse(panel.emit_button.isEnabled())

    def test_manual_emission_uses_the_displayed_trial_and_rejects_stale_results(self):
        import json
        from temsim.gui.single_electron_panel import SingleElectronTrace
        panel = SingleElectronPanel()
        self.addCleanup(panel.close)
        self.addCleanup(panel.shutdown)
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        proposal = folder / "proposal.json"
        plan = dict(field_sha256="trial-field", foil_diameter_um=100.)
        proposal.write_text(json.dumps(plan), encoding="utf-8")
        panel.set_illumination_trial(proposal)
        with patch.object(panel.process, "start") as start:
            panel.emit_button.click()
            args = start.call_args.args[1]
            self.assertEqual(args[:2], ["-m", "temsim.fem.single_electron"])
            self.assertEqual(args[-2:], ["--proposal", str(proposal)])
        launch = panel._launch
        info = dict(plan, working_point=self.profile["case"], emission=launch,
                    initial_energy_ev=launch["energy_ev"], final_energy_ev=3.e5,
                    electrode_request_sha256=self.profile["electrode_request_sha256"],
                    outcome="reached_specimen", component="specimen_upper_surface")
        path = folder / "trajectory.npz"
        np.savez(path, x_mm=[0.], y_mm=[0.], z_mm=[1500.], metadata_json=json.dumps(info))
        panel.result = SingleElectronTrace.read(path, launch, self.profile, proposal=proposal)
        with self.assertRaisesRegex(ValueError, "different FEM fields"):
            SingleElectronTrace.read(path, launch, self.profile)
        proposal.write_text(json.dumps(plan | {"foil_diameter_um": 50.}), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "different FEM fields"):
            SingleElectronTrace.read(path, launch, self.profile, proposal=proposal)
        panel.set_illumination_trial(None)
        self.assertTrue(panel._cancelled)
        self.assertIsNone(panel.result)

    def test_count_examples_match_records_and_clear_on_edit(self):
        from temsim.fem.detector_counts import audit_channels
        dialog = Si110Dialog(self.path, self.profile)
        self.addCleanup(dialog.close)
        for key, expected in (("neither", 39941), ("archived", 67723)):
            dialog.variant.setCurrentIndex(dialog.variant.findData(key))
            self.assertIn(f"{expected:,} hits", dialog.status.text())
            self.assertEqual(audit_channels(dialog.output)["counts"]["detected"], expected)
            image = dialog.picture.pixmap().toImage()
            dialog.paths_button.click()
            self.assertNotEqual(dialog.picture.pixmap().toImage(), image)
            self.assertEqual(dialog.paths_button.text(), "Count image")
        dialog.dwell.setValue(500.)
        self.assertIsNone(dialog.output)
        self.assertFalse(dialog.paths_button.isEnabled())
        self.assertTrue(dialog.picture.pixmap().isNull())
        self.assertFalse(dialog.folder.isEnabled())
        dialog.length.setValue(45.)
        dialog.seed.setValue(37)
        dialog.objective.setValue(50.)
        self.assertEqual(dialog.arguments(), ["--archived", "--camera-length-mm", "45.0",
                                              "--dwell-us", "500.0", "--shot-seed", "37",
                                              "--objective-um", "50.0"])

    def test_projector_targets_are_separate_and_cancel_stale_overlay(self):
        from temsim.gui.projector_controls import ProjectorBar
        bar = ProjectorBar()
        self.addCleanup(bar.close)
        self.assertEqual(bar.scale.value(), 50.)
        bar.scale.setValue(70.)
        bar.mode.setCurrentIndex(1)
        self.assertEqual(bar.scale.value(), 100000.)
        bar.mode.setCurrentIndex(2)
        self.assertEqual(bar.scale.value(), 50.)
        bar.mode.setCurrentIndex(0)
        self.assertEqual(bar.scale.value(), 70.)
        with patch("temsim.gui.projector_controls.QProcess.start") as start:
            bar.bind(self.path, self.profile, {"sample": 1}, None, Path("current"))
            args = start.call_args.args[-1]
            self.assertEqual(args[-4:], ["--target", "70.0", "--incident", "current"])
            self.assertIsNotNone(bar.worker)
            bar.mode.setCurrentIndex(3)
            self.assertIsNone(bar.worker)
            self.assertFalse(bar.apply.isEnabled())
            bar.bind(self.path, self.profile, {"sample": 1, "illumination": {"mode": "micro_probe"}}, None)
            bar.mode.setCurrentIndex(1)
            self.assertEqual(bar.scale.value(), 100000.)
            bar.scale.setValue(8000.)
            bar.bind(self.path, self.profile, {"sample": 1}, None)
            self.assertEqual(bar.scale.value(), 8000.)
            bar.reset()

    def test_nonlinear_haadf_only_loads_its_own_geometry_and_settings(self):
        from PySide6.QtCore import QProcess
        dialog = Si110Dialog(self.path, self.profile, projector_model="nonlinear")
        self.addCleanup(dialog.close)
        self.assertEqual(dialog.output.parent.name, "nonlinear")
        for variant in ("neither", "archived", "both", "installed"):
            dialog.variant.setCurrentIndex(dialog.variant.findData(variant))
            self.assertIn("--nonlinear-projector", dialog.arguments())
            if variant == "neither":
                self.assertEqual(dialog.output.parent.name, "nonlinear")
            else:
                self.assertIsNone(dialog.output)
        dialog.variant.setCurrentIndex(dialog.variant.findData("neither"))
        dialog.material.setCurrentIndex(dialog.material.findData("linear"))
        example = dialog.output
        self.assertIsNotNone(example)
        dialog.paths_button.click()
        dialog.material.setCurrentIndex(dialog.material.findData("compact"))
        self.assertIn("design trial", dialog.status.text())
        self.assertEqual(dialog.output.parent.name, "compact")
        self.assertFalse(dialog.paths_button.isChecked())
        self.assertFalse(dialog.picture.pixmap().isNull())
        dialog.seed.setValue(9)
        self.assertTrue(dialog.picture.pixmap().isNull())
        self.assertFalse(dialog.paths_button.isEnabled())
        self.assertIsNone(dialog.output)
        dialog.seed.setValue(4721)
        self.assertEqual(dialog.output.parent.name, "compact")
        dialog._show(example / "si110.npz", example / "si110.png", "Calculated")
        self.assertIn("material model", dialog.status.text())
        self.assertIsNone(dialog.output)
        with patch.object(dialog.process, "start") as worker:
            dialog.run.click()
            self.assertEqual(worker.call_args.args[1][-2:], ["--nonlinear-projector", "--compact-projector"])
            self.assertFalse(dialog.material.isEnabled())
            dialog._finished(1, QProcess.CrashExit)
        self.assertTrue(dialog.material.isEnabled())
        self.assertIsNone(dialog.output)

    def test_projector_material_change_cancels_the_previous_run(self):
        from temsim.gui.projector_controls import ProjectorBar
        bar = ProjectorBar()
        self.addCleanup(bar.close)
        events = []
        bar.changed.connect(events.append)
        with patch("temsim.gui.projector_controls.QProcess.start") as start:
            bar.bind(self.path, self.profile, {"sample": 1}, None)
            self.assertIn("--reference", start.call_args.args[1])
            self.assertNotIn("--nonlinear-projector", start.call_args.args[1])
            bar.material.setCurrentIndex(bar.material.findData("nonlinear"))
            self.assertIsNone(bar.worker)
            self.assertIsNone(events[-1])
            self.assertFalse(bar.folder.isEnabled())
            bar.apply.click()
            self.assertIn("--nonlinear-projector", start.call_args.args[1])
            self.assertNotIn("--compact-projector", start.call_args.args[1])
            bar.material.setCurrentIndex(bar.material.findData("compact"))
            self.assertIsNone(bar.worker)
            self.assertIn("design trial", bar.info.text())
            bar.apply.click()
            self.assertEqual(start.call_args.args[1][-2:], ["--nonlinear-projector", "--compact-projector"])
            bar.material.setCurrentIndex(bar.material.findData("compact_linear"))
            self.assertIsNone(bar.worker)
            self.assertIn("Bz²", bar.info.text())
            bar.apply.click()
            self.assertNotIn("--nonlinear-projector", start.call_args.args[1])
            self.assertEqual(start.call_args.args[1][-1], "--compact-projector")
            bar.mode.setCurrentIndex(3)
            self.assertFalse(bar.material.isEnabled())
            bar.reset()

    def test_linear_compact_haadf_passes_only_the_geometry_flag(self):
        dialog = Si110Dialog(self.path, self.profile, projector_model="compact_linear")
        self.addCleanup(dialog.close)
        dialog.seed.setValue(3)
        self.assertIsNone(dialog.output)
        self.assertIn("no saturation", dialog.material.currentText())
        self.assertIn("Bz²", dialog.status.text())
        self.assertIn("--compact-projector", dialog.arguments())
        self.assertNotIn("--nonlinear-projector", dialog.arguments())
        dialog.material.setCurrentIndex(dialog.material.findData("compact"))
        self.assertIn("--nonlinear-projector", dialog.arguments())

    def test_projection_tooltip_separates_equivalent_drives_from_winding_currents(self):
        from temsim.gui.projector_controls import _projection_tooltip
        report = dict(calibration=dict(currents_a=dict(P2=7.), coil_currents_a=dict(P2=3.)),
                      scope="Example", energy_source="300 kV")
        tip = _projection_tooltip(report, "compact_linear")
        self.assertIn("Installed-equivalent drives (A)\nP2   +7", tip)
        self.assertIn("Simulated winding currents (A)\nP2   +3", tip)
        self.assertNotIn("+3", _projection_tooltip(report, "linear"))

    def test_projector_overlay_must_meet_the_same_incident_rays(self):
        from temsim.fem.projector import save_projection
        from temsim.fem.ray_paths import FEMRayPaths
        from temsim.fem.relay import reference
        from temsim.gui.projector_controls import load_projection
        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder) / "calibrated"
            source = FEMRayPaths(np.array([0., 1.]), np.zeros((2, 2, 2)),
                                 np.array([17, 20]), np.array([2, 3]))
            report = dict(incident_sha256="abc", reference=reference(self.profile), specimen_rays=1,
                          validation=dict(status="PASS"), calibration=dict(mode="imaging", target=10000.),
                          geometry=dict(detector="camera", detector_z_mm=2.))
            save_projection(out, report, dict(z_mm=np.array([1., 2.]), xy_mm=np.zeros((1, 2, 2)),
                                              source_ids=np.array([20]), hit=np.array([True])))
            args = (out, self.profile, dict(field_sha256="abc", sample=1), source, "imaging", "camera", 10000.)
            self.assertEqual(load_projection(*args)[1].groups.tolist(), [4])
            with self.assertRaisesRegex(ValueError, "material model"):
                load_projection(*args, model="nonlinear")
            source.xy_mm[1,-1,0] = .001
            with self.assertRaises(ValueError):
                load_projection(*args)
            source.xy_mm[1,-1,0] = 0.
            source.source_ids[1] = 7
            with self.assertRaises(ValueError):
                load_projection(*args)
            source.source_ids[1] = 20
            with (out / "paths.npz").open("ab") as stream:
                stream.write(b"corrupted")
            with self.assertRaises(ValueError):
                load_projection(*args)
