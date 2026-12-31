"""Manual B condenser settings belong to one illumination and never select a projector."""
from contextlib import redirect_stderr
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtCore import QProcess
from PySide6.QtWidgets import QApplication

from temsim.fem import normal_default as normal
from temsim.fem.illumination import LENSES, packs, read_lenses, set_lenses
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import trial_trace
from temsim.gui.illumination_controls import FEMIlluminationDialog, TEM_B, tem_b_options
from temsim.gui.joint_fem_page import JointFEMPage
from tests.fem.test_normal_default import make_trace
from tools.nanoprobe_total_field.illumination import parse_args


class CondenserEditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.manifest = default_fem_profile()
        cls.profile = load_profile(cls.manifest)

    def test_condenser_and_objective_currents_are_independent_for_each_design(self):
        trims = dict(C1=-7.62, C2=-7.185, C3=-3.301, Mini=829.8, OL=-11.978)
        for mode, design in (("micro_probe", TEM_B), (normal.MODE, normal.DUAL_GAP)):
            with self.subTest(mode=mode):
                dialog = FEMIlluminationDialog(mode, self.profile, self.manifest)
                self.addCleanup(dialog.close)
                original = tem_b_options() if design == TEM_B else normal.dual_gap_options()
                self.assertEqual(dialog.arguments(), original)
                for (check, spin), value in zip(dialog._controls, trims.values()):
                    check.setChecked(True)
                    spin.setValue(value)
                options = dialog.arguments()
                args = parse_args(["trial", *options])
                self.assertEqual(dict(args.current), trims)
                self.assertFalse(args.focus_lens or args.probe_current)
                self.assertEqual(args.aperture_um, 100.)
                dialog.design.setCurrentIndex(dialog.design.findData("installed"))
                self.assertNotIn("--current", dialog.arguments())
                dialog.design.setCurrentIndex(dialog.design.findData(design))
                self.assertEqual(dialog.arguments(), options)
                for check, _ in dialog._controls:
                    check.setChecked(False)
                self.assertEqual(dialog.arguments(), original)
        for extra in (["--current", "OL=-11.", "--current", "OL=-12."], ["--current", "TL12=3."],
                      ["--current", "C1=1.", "--current", "C1=2."],
                      ["--probe-current", "qpolx=1."]):
            with self.subTest(extra=extra), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args(["trial", *tem_b_options(), *extra])

    def _trial(self, mode, trims):
        folder = Path(self.enterContext(TemporaryDirectory()))
        result = make_trace(folder, self.profile, dual_gap=True)
        plan = result["illumination"]
        base = plan["current_A"]
        if mode == "micro_probe":
            base = {key: value if key.partition("/")[0] in LENSES.values() else 0.
                    for key, value in base.items()}
            plan.update(mode=mode, geometry="split", tem_b=True, round_only=True,
                        pencil={"edge_mrad": .002}, condenser_base_A=read_lenses(base),
                        condenser_overrides_A=trims)
            result["microprobe_crossovers"] = result.pop("relative_crossovers")
            options = tem_b_options(currents=trims)
        else:
            options = normal.dual_gap_options()
            for name, value in trims.items():
                options.extend(["--current", f"{name}={value}"])
        plan["current_A"] = set_lenses(base, trims)
        plan["lenses_A"] = read_lenses(plan["current_A"])
        (folder / "proposal.json").write_text(json.dumps(plan), encoding="utf-8")
        (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
        if mode == "micro_probe":
            checked, _ = trial_trace(folder, self.profile)
            result["incident_cone"] = checked["incident_cone"]
            (folder / "result.json").write_text(json.dumps(result), encoding="utf-8")
        return folder, mode, options

    def _page(self):
        page = JointFEMPage()
        self.addCleanup(page.close)
        self.addCleanup(page.shutdown)
        page._active = True
        page.projector.mode.setCurrentIndex(3)
        page.total_field_manifest = self.manifest
        page.profile = self.profile
        return page

    def test_measured_cone_cannot_be_replaced_by_a_pencil_or_an_automatic_launch(self):
        page = self._page()
        trial = self._trial("micro_probe", dict(C1=-7.6, C2=-7.2))
        page._show_illumination(*trial)
        page._set_job_controls(True)
        report = page.result
        self.assertTrue(normal.matches_adjusted_tem_b(report, self.profile))
        self.assertFalse(normal.matches_tem_b(report, self.profile))
        self.assertFalse(normal.matches_b_projector(report, self.profile))
        self.assertIn("αmax", page.probe_details.text())
        self.assertNotIn("FAIL", page.probe_details.text())
        self.assertEqual(report["incident_cone"]["status"], "MEASURED")
        with patch("temsim.gui.projector_controls.QProcess.start"):
            page.projector.mode.setCurrentIndex(4)
            self.assertFalse(page.tem_camera.isEnabled())
            self.assertIn("Manual Microprobe", page.validation_label.text())
            self.assertIn("reference 0.5 mrad", page.validation_label.text())
            self.assertNotIn("FAIL", page.validation_label.text())
        with self.assertRaisesRegex(ValueError, "Microprobe"):
            page._show_illumination(trial[0], trial[1], tem_b_options())
        report["incident_cone"]["status"] = "PASS"
        (trial[0]/"result.json").write_text(json.dumps(report), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "angular spread"):
            page._show_illumination(*trial)
        plan = report["illumination"]
        changed = plan["current_A"].copy()
        changed[packs(changed, "OL")[-1]] += .1
        other = dict(plan, current_A=changed)
        self.assertFalse(normal.matches_adjusted_tem_b(dict(report, illumination=other), self.profile))
        for lens in ("OL", "TL12", "C3"):
            currents = set_lenses(plan["current_A"], {lens: 0.1})
            other = dict(plan, current_A=currents, lenses_A=read_lenses(currents))
            self.assertFalse(normal.matches_adjusted_tem_b(dict(report, illumination=other), self.profile))

    def test_failed_launch_retries_the_same_currents(self):
        page = self._page()
        options = tem_b_options(currents={"C2": -7.})
        page._trial = Path("failed"), "micro_probe", options
        page._finished(1, QProcess.CrashExit)
        with patch.object(page, "_run_illumination") as run:
            page.retrace.click()
            run.assert_called_once_with("micro_probe", options)

    def test_reference_and_apply_mode_recover_each_successful_launch_separately(self):
        page = self._page()
        nano = self._trial(normal.MODE, dict(C1=-7.1, C3=-3.8, OL=-11.93))
        micro = self._trial("micro_probe", dict(C1=-7.6, C2=-7.2, Mini=829.8, OL=-11.91))
        for trial in (nano, micro):
            page._show_illumination(*trial)
            page._set_job_controls(True)
            self.assertIn("Manual", page.working_point.currentText())
        with patch.object(page, "_run_illumination") as run, patch.object(FEMIlluminationDialog, "exec", return_value=1):
            page.apply_illumination(normal.MODE)
            run.assert_called_once_with(*nano[1:])
        with patch.object(page, "start"):
            page.working_point.setCurrentIndex(0)
            self.assertEqual(page._resume_illumination, nano[1:])
            page.working_point.setCurrentIndex(page.working_point.findData(TEM_B))
            self.assertEqual(page._resume_illumination, micro[1:])
            page._restore()
            self.assertIsNone(page._resume_illumination)
            self.assertEqual(page._preset(), ("micro_probe", tem_b_options()))
            page.working_point.setCurrentIndex(0)
            self.assertEqual(page._resume_illumination, nano[1:])
