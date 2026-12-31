"""The FEM page uses the current population and never sends display corrections to the camera."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtWidgets import QApplication

from temsim.fem.ronchi_records import write_json
from temsim.gui.fem_ronchigram import RonchigramDialog


class RonchigramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.report = dict(illumination=dict(mode="nano_probe"), sample=155, sample_nA=2.,
                           field_sha256="f", landings_sha256="l")
        self.data = dict(schema="fem-specimen-aberrations-v1", illumination="nano_probe", rays=155,
                         field_sha256="f", landings_sha256="l", reference_mrad=30., cc_mm=None,
                         residual_rms_nm=.008, energy_eV=300000., order_rms_pm={"1": 10.},
                         terms={"C10": dict(azimuth_deg=None, above_sensitivity=True, value_nm=-1.,
                                           radial_pm=-30., jackknife_pm=.1, order_change_pm=.01)})
        self.enterContext(patch("temsim.gui.fem_ronchigram.application_cache_root", return_value=self.root))

    def dialog(self, enabled):
        d = RonchigramDialog("manifest", self.root/"population", self.report, allow_exposure=enabled)
        self.addCleanup(d.close)
        return d

    def test_illumination_only_never_runs_carbon(self):
        d = self.dialog(False)
        with patch.object(d.process, "start") as start:
            d.start(True)
            start.assert_not_called()
            d.measure.click()
            args = start.call_args.args[1]
            self.assertIn("--orders-only", args)
            self.assertNotIn("--camera-cache", args)
            self.assertFalse(d.measure.isEnabled())
        write_json(self.root/"aberrations.json", self.data)
        d.load_folder(self.root, exposure=False)
        self.assertEqual(d.table.item(0, 1).text(), "-1 nm")
        self.report["landings_sha256"] = "changed"
        with self.assertRaises(ValueError):
            d.load_folder(self.root, exposure=False)
        self.assertEqual(d.table.rowCount(), 0)
        self.assertIsNone(d.output)

    def test_pencils_do_not_replace_incident_population(self):
        d = self.dialog(False)
        write_json(self.root/"aberrations.json", self.data)
        mono = dict(self.data, rays=1536)
        write_json(self.root/"pencils.json", dict(schema="normal-b-object-plane-v1", landings_sha256="l",
                   field_sha256="f", population=self.data, axial_tip=mono, axial_exit=mono,
                   fixed_exit_cc=dict(cc_mm=2.75)))
        d.load_folder(self.root, exposure=False)
        self.assertEqual(d.distribution.count(), 3)
        d.distribution.setCurrentIndex(2)
        self.assertIn("Paraxial Cc +2.75", d.fit.text())
        self.assertEqual(d.report["sample"], 155)
        d.distribution.setCurrentIndex(0)
        self.assertIn("Full beam", d.fit.text())

    def test_expose_uses_current_trial(self):
        d = self.dialog(True)
        d.fields["defocus-nm"].setValue(-23.5)
        d.controls.setChecked(True)
        with patch.object(d.process, "start") as start:
            d.expose.click()
            args = start.call_args.args[1]
            self.assertEqual(args[args.index("--illumination")+1], str(self.root/"population"))
            self.assertEqual(args[args.index("--defocus-nm")+1], "-23.5")
            self.assertIn("--controls", args)
            self.assertNotIn("--orders-only", args)
            self.assertFalse(d.options.isEnabled())

    def test_vacuum_division_is_display_only(self):
        d = self.dialog(True)
        d.vacuum = np.full((16, 16), 180, dtype=int)
        raw = np.full((16, 16), 176, dtype=int)
        d.record = dict(camera=dict(geometry=dict(pitch_um=28.), calibration=dict(camera_length_mm=300.)))
        d.selection.blockSignals(True)
        d.selection.addItems(["Vacuum", "Foil"])
        d.selection.setCurrentIndex(1)
        d.selection.blockSignals(False)
        d.frame = raw
        d.ratio.setEnabled(True)
        d._display()
        np.testing.assert_array_equal(d.image.image, raw)
        d.ratio.setChecked(True)
        np.testing.assert_allclose(d.image.image, 176./180.)
        np.testing.assert_array_equal(d.frame, 176)
        np.testing.assert_array_equal(d.vacuum, 180)
        d.ratio.setChecked(False)
        np.testing.assert_array_equal(d.image.image, raw)
