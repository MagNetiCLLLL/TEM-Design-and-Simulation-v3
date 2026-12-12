"""Small saved results exercise the read-only browser without running CAD."""

import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication

from temsim.cad import qualification
from temsim.gui import mechanical_register


def snapshot():
    scenario = dict(name="combined", margin_mm=-.005, tilt_mrad=2., tilt_loss_mm=.015,
                    radial_error_per_surface_mm=.01, offset_mm=.03, offset_limit_mm=.025,
                    radial_error_limit_per_surface_mm=.0075, tilt_limit_mrad=None)
    fit = dict(status="review", variant="Probe", key="insert", peer_key="pole_tip",
               check="dph_outer", nominal_mm=.06, margin_mm=-.005, engagement_mm=15.,
               lever_mm=7.5, scenarios=[scenario], detail="Outer cover to pole tip.",
               support_trial=dict(carrier_mm=.035, cover_mm=.035, original_bond_mm=.01,
                                  bond_mm=.015, nominal_mm=.07, margin_mm=.005))
    joint = dict(upstream="Gun", downstream="Probe", z_mm=50., radial_overlap_mm=-.1,
                 upstream_bore_id_mm=4., downstream_bore_id_mm=6., contact="separated")
    path = dict(status="review", modules=["Gun", "Probe"], start_z_mm=0., end_z_mm=90.,
                bore_count=2, liner_count=2, physical_liner_count=2, minimum_bore_id_mm=4.,
                minimum_tube_wall_mm=.45, slot_count=1, tube_restrictions=["strip"],
                unsupported_join_count=1, component_join_count=0, join_count=1,
                max_radial_gap_mm=.1, joins=[joint], detail="Vacuum sealing is unverified.")
    bad = dict(path, status="error", modules=["Other"], detail="Bore gap.", joins=[])
    return dict(schema=qualification.SCHEMA, corrector=[fit], vacuum=[path, bad],
                sources={"column.toml": "frozen"})


class InstrumentMechanicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])

    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        folder = root / "docs/mechanical"
        (folder / "instrument").mkdir(parents=True)
        (folder / "qualification").mkdir()
        self.fits = folder / "qualification/Fits.json.gz"
        trial = dict(existing=[], changes={"port_mm": 2}, step=dict(reimported_solid_count=1, overlaps=[]),
                     disposition="Installed port")
        inventory = dict(schema="temsim-mechanics-v1", catalog=dict(module_count=0, assembly_count=0),
                         summary=dict(checks={}), modules=[], fit_trials={"holder": trial})
        with gzip.open(folder / "instrument/Inventory.json.gz", "wt", encoding="utf-8") as stream:
            json.dump(inventory, stream)
        self.fits.write_bytes(gzip.compress(json.dumps(snapshot()).encode()))
        self.sources = self.enterContext(patch.object(qualification, "source_fingerprints",
                                                       return_value={"column.toml": "frozen"}))
        self.enterContext(patch.object(qualification, "qualify", side_effect=AssertionError("Live calculation")))
        with patch.object(mechanical_register, "bundled_root", return_value=root):
            self.ui = mechanical_register.MechanicalRegister()
        self.addCleanup(self.ui.close)
        self.sources.assert_not_called()

    def test_corrector_assumptions_filter_and_staleness(self):
        ui = self.ui
        ui.section.setCurrentText("Corrector fits")
        self.assertIn("match", ui.title.text())
        self.assertIn("Hard-edge", ui.note.text())
        ui.query.setText("REVIEW pole_tip Combined")
        self.assertEqual(ui.model.rowCount(), 1)
        self.assertEqual(ui.model.index(0, 5).data(), "-0.005")
        self.assertIn("Support trial only", ui.details.toPlainText())
        self.assertIn("tilt — mrad", ui.details.toPlainText())
        ui.raw.setChecked(True)
        self.assertEqual(json.loads(ui.details.toPlainText()), snapshot()["corrector"][0])
        ui.query.setText("absent")
        self.assertEqual(ui.details.toPlainText(), "")
        self.sources.assert_called_once()
        self.sources.return_value = {}
        ui.section.setCurrentText("Vacuum continuity")
        self.assertIn("Outdated", ui.title.text())
        self.assertIn("column.toml", ui.title.toolTip())

    def test_vacuum_distinguishes_failed_paths_from_measured_gaps(self):
        ui = self.ui
        ui.section.setCurrentText("Vacuum continuity")
        self.assertEqual(ui.model.index(0, 0).data(), "error")
        self.assertEqual(ui.model.index(0, 3).data(), "—")
        self.assertIn("Bore gap.", ui.details.toPlainText())
        ui.query.setText("Gun separated strip")
        self.assertEqual(ui.model.rowCount(), 1)
        self.assertEqual(ui.model.index(0, 3).data(), "0.1")
        self.assertIn("Radial overlap -0.1 mm", ui.details.toPlainText())
        self.assertIn("Bore ID 4 → 6 mm", ui.details.toPlainText())

    def test_missing_or_invalid_results_leave_inventory_available(self):
        ui = self.ui
        self.fits.unlink()
        for section in ("Corrector fits", "Vacuum continuity"):
            ui.section.setCurrentText(section)
            self.assertIn("unavailable", ui.title.text())
            self.assertEqual(ui.model.rowCount(), 0)
            self.fits.write_bytes(b"invalid")
        self.sources.assert_not_called()
        ui.section.setCurrentText("Fit trials")
        self.assertIn("Baseline positive-volume intersections", ui.details.toPlainText())
        self.assertIn("Installed port", ui.details.toPlainText())
