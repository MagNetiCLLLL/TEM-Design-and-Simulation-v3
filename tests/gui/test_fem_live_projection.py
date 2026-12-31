"""Exercise the live projector's independent, held downstream drives."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from temsim.fem.projection_state import freeze_projection, receiver_transfer_supported
from temsim.gui.fem_live_projection import apply_live_projector, live_projector_currents
from temsim.gui.projector_controls import ProjectorBar, QProcess


class LiveProjectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.launch = self.enterContext(patch.object(QProcess, "start"))
        self.enterContext(patch("temsim.gui.projector_controls._normal_b", return_value=True))
        self.enterContext(patch("temsim.gui.projector_controls.application_cache_root", return_value=Path("private")))
        self.enterContext(patch("temsim.gui.projector_controls.post_field_caption", return_value=""))
        self.enterContext(patch("temsim.gui.projector_controls._projection_tooltip", return_value=""))
        self.bar = ProjectorBar()
        self.addCleanup(self.bar.reset)
        self.data = dict(projection_family="standard", illumination_mode="nano_probe", energy_source="test",
                         calibration=dict(mode="diffraction", detector="flu_screen", target=50., energy_ev=3.e5,
                                          branch="normal-b-projection-v3", physical_objective=True,
                                          currents_a=dict(OL=-11., DL=-5., IL=2., P1=-3., P2=4.)),
                         geometry=dict(detector="flu_screen"), validation=dict(status="PASS", a_norm=0., b_norm_mm=50.),
                         detector_rays=4, specimen_rays=5, detector_pA=15., blocked=1, missed=0)

    def bind(self):
        beam = dict(illumination=dict(mode="nano_probe"), sample=5, landings_sha256="first")
        with patch("temsim.gui.projector_controls.load_projection", return_value=(self.data, None)):
            self.bar.bind(Path("profile"), {}, beam, None, Path("incident"), projection=Path("projection"))
        return beam

    def test_fresh_drives_are_applied_to_the_same_incident_and_held_on_rebind(self):
        bar = self.bar
        done = []
        bar.job_finished.connect(done.append)
        self.assertEqual(live_projector_currents(bar), {})
        beam = self.bind()
        initial = freeze_projection(self.data)
        apply_live_projector(bar, {"P2": 4.125})
        self.assertIs(bar.inputs[2], beam)
        args = self.launch.call_args.args[1]
        self.assertEqual(args[args.index("--incident")+1], "incident")
        held = json.loads(args[args.index("--held-projection")+1])
        self.assertEqual(held, dict(initial, manual_projector=True, currents_a=dict(initial["currents_a"], P2=4.125)))
        self.assertEqual(live_projector_currents(bar)["P2"], 4.)
        manual = dict(self.data, manual_projector=True, held_projector=True,
                      validation=dict(status="MEASURED", a_norm=.15, b_norm_mm=51.),
                      calibration=dict(self.data["calibration"], currents_a=held["currents_a"],
                                       validation=dict(status="MEASURED", a=.15, b_mm=51.)))
        self.assertFalse(receiver_transfer_supported(manual))
        with patch("temsim.gui.projector_controls.load_projection", return_value=(manual, None)):
            bar.worker.finished.emit(0, QProcess.NormalExit)
        self.assertEqual(done, [True])
        self.assertIn("uncalibrated", bar.info.text())
        self.assertEqual(live_projector_currents(bar)["P2"], 4.125)
        bar.reset()
        self.assertEqual(live_projector_currents(bar), {})
        bar.bind(Path("profile"), {}, dict(illumination=dict(mode="micro_probe"), sample=6),
                 None, Path("next"))
        args = self.launch.call_args.args[1]
        self.assertEqual(args[args.index("--incident")+1], "next")
        self.assertEqual(json.loads(args[args.index("--held-projection")+1]), held)
        bar.cancel()
        self.assertEqual(done, [True, False])

    def test_signed_image_drive_is_independent_and_ol_follows_the_new_beam(self):
        from temsim.fem.image_drives import ROUND, POLAR, QUADRATURES

        currents = dict.fromkeys(ROUND + POLAR + tuple(QUADRATURES), 0.)
        currents["TL11"] = -3.5
        self.data["calibration"]["image_corrector"] = dict(
            currents_a=currents, rotation_rad=dict.fromkeys(POLAR + tuple(QUADRATURES), 0.),
            cartridge_A={"fixed": 1.})
        beam = self.bind()
        actual = live_projector_currents(self.bar)
        self.assertNotIn("OL", actual)
        self.assertEqual(len(actual), 17)
        self.assertEqual(actual["Image TL11"], -3.5)
        apply_live_projector(self.bar, {"Image HX1 Y": -.125, "Image HP1": .037})
        args = self.launch.call_args.args[1]
        held = json.loads(args[args.index("--held-projection")+1])
        self.assertIs(self.bar.inputs[2], beam)
        self.assertEqual(held["currents_a"], self.data["calibration"]["currents_a"])
        image = held["image_currents_a"]
        self.assertEqual(image["HX1 Y"], -.125)
        self.assertEqual(image["HX1 X"], 0.)
        self.assertEqual(image["HP1"], .037)
        self.assertEqual(actual["Image HP1"], 0.)
        self.bar.cancel()
        self.bar.reset()
        new = dict(illumination=dict(mode="nano_probe", lenses_A={"OL": -10.25}), sample=5)
        self.bar.bind(Path("profile"), {}, new, None, Path("new-beam"))
        args = self.launch.call_args.args[1]
        updated = json.loads(args[args.index("--held-projection")+1])
        self.assertTrue(updated["manual_projector"])
        self.assertEqual(updated["currents_a"], dict(held["currents_a"], OL=-10.25))
        self.assertEqual(updated["image_currents_a"], freeze_projection(self.data)["image_currents_a"])
        self.bar.cancel()

    def test_reject_untrusted_controls_and_unrequested_drives(self):
        self.bind()
        for changes in ({"OL": 5.}, {"C2": 3.}, {"P1": True}, {"P2": float("nan")}, {}):
            with self.assertRaises(ValueError):
                apply_live_projector(self.bar, changes)
        self.launch.assert_not_called()
        done = []
        self.bar.job_finished.connect(done.append)
        apply_live_projector(self.bar, {"P1": 1.})
        with patch("temsim.gui.projector_controls.load_projection", return_value=(self.data, None)):
            self.bar.worker.finished.emit(0, QProcess.NormalExit)
        self.assertEqual(done, [False])
        self.assertIsNone(self.bar.output)
        self.assertEqual(live_projector_currents(self.bar)["P1"], -3.)
        self.bar.scale.setValue(51.)
        self.assertEqual(live_projector_currents(self.bar), {})
