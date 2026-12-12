"""Cross-check the full-instrument register against CAD, catalog and independent STEP receipts."""
from collections import Counter
from copy import deepcopy
import csv
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import unittest
from unittest.mock import patch

from temsim.cad.assembly_step import find_overlaps
from temsim.cad.fit_trials import c3_trial, holder_checks, holder_trial
from temsim.cad.inventory import part_record
from temsim.cad.mechanical_report import generate
from temsim.module_manifest import read_document
from temsim.paths import INSTRUMENT_CONFIG_ROOT, bundled_root


class MechanicalRegisterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.folder = bundled_root() / "docs/mechanical/instrument"
        with gzip.open(cls.folder / "Inventory.json.gz", "rt", encoding="utf-8") as stream:
            cls.data = json.load(stream)
        column = read_document(INSTRUMENT_CONFIG_ROOT / "column/C3_ProbeCorrector.toml")
        cls.rows = {p["key"]: p for p in column["parts"]}

    def test_snapshot_has_all_variants_and_both_blanker_states(self):
        modules = self.data["modules"]
        assemblies = self.data["assemblies"]
        sizes = {m["variant"]: len(m["parts"]) for m in modules}
        self.assertEqual(len(sizes), 13)
        self.assertEqual(sum(sizes.values()), 912)
        self.assertEqual(len({tuple(a["modules"]) for a in assemblies}), 84)
        self.assertEqual(Counter(len(a["modules"]) for a in assemblies), {3: 42, 4: 42})
        for a in assemblies:
            self.assertEqual(a["parts"], sum(sizes[k] for k in a["modules"]))
            self.assertTrue(all(0 < p["inner_mm"] < p["nominal_outer_mm"] for p in a["liners"]))
            self.assertEqual(len({p["index"] for p in a["liners"]}), len(a["liners"]))
        for m in modules:
            keys = {p["key"] for p in m["parts"]}
            self.assertTrue(all(c["key"] in keys for c in m["checks"]))
            self.assertFalse(any(p["unmatched"] for p in m["parts"]))
            self.assertTrue(all((bundled_root() / p["definition"]).is_file() for p in m["parts"]))
        with self.assertRaises(FileExistsError):
            generate(self.folder)

    def test_material_intervals_are_distinct_from_allocation(self):
        coil = self.rows["objective_lens_excitation_coil"]
        record = part_record(coil, self.rows, "test")
        self.assertEqual(record["dimensions"]["length_mm"], 162)
        spans = record["material_intervals_mm"]
        self.assertEqual([round(b-a, 6) for a, b in spans], [145., 145.])
        channels = [p for m in self.data["modules"] for p in m["parts"] if p["role"] == "winding_only"]
        self.assertTrue(channels)
        self.assertTrue(all(p["cad"] for p in channels))

    def test_sharing_and_branch_coordinates(self):
        parts = [p for m in self.data["modules"] for p in m["parts"]]
        owners = {p["definition"] for p in parts if p["key"] == "sample_stage"}
        self.assertEqual(owners, {"configs/subassemblies/sample_stage.toml"})
        multi = next(p for p in parts if p["key"] == "energy_filter_multipole_01")
        self.assertEqual(multi["dimensions"]["length_mm"], 0)
        self.assertEqual(multi["dimensions"]["path_center_mm"], 25)
        self.assertEqual(multi["dimensions"]["housing_length_mm"], 22)

    def test_c3_and_holder_conflicts_resolve_without_mutating_assembly(self):
        source = deepcopy(self.rows)
        for build, count in ((c3_trial, 4), (holder_trial, 1)):
            installed, candidate, _ = build(self.rows)
            clashes = find_overlaps(installed)
            self.assertEqual(len(clashes), count)
            self.assertEqual(find_overlaps(candidate), [])
            if count == 4:
                self.assertAlmostEqual(sum(c["volume_mm3"] for c in clashes),
                                       2*math.pi*(78**2-48**2)*2.5)
        self.assertEqual(self.rows, source)
        for invalid in (0., 2., float("nan")):
            with self.assertRaises(ValueError):
                c3_trial(self.rows, allowance=invalid)

    def test_grid_and_port_dimensions_are_checked(self):
        grids = self.data["grid_catalog"]
        checks = {item["check"]: item for item in holder_checks(self.rows, grids)}
        self.assertEqual(checks["grid_seat"]["value_mm"], .025)
        self.assertEqual(checks["shaft_bore"]["value_mm"], 1)
        too_large = dict(grids, outer_diameter_mm=3.2)
        self.assertTrue(any(c["status"] == "error" and c["check"] == "grid_seat"
                            for c in holder_checks(self.rows, too_large)))

    def test_export_digests_and_check_totals(self):
        trials = json.loads((self.folder / "Fit-trials.json").read_text(encoding="utf-8"))
        self.assertEqual(self.data["fit_trials"], trials)
        for name, study in trials.items():
            receipt = study["step"]
            self.assertEqual(receipt["overlaps"], [])
            self.assertEqual(receipt["sha256"], hashlib.sha256((self.folder / (name+".step")).read_bytes()).hexdigest())
        with (self.folder / "Checks.csv").open(encoding="utf-8-sig", newline="") as stream:
            checks = list(csv.DictReader(stream))
        self.assertEqual(Counter(c["Status"] for c in checks), self.data["summary"]["checks"])
        self.assertIn("Installed mechanical CAD", trials["Objective-access"]["disposition"])
        bridge, = (c for c in checks if c["Check"] == "holder_bridge")
        self.assertEqual(bridge["Status"], "pass")
        self.assertEqual(float(bridge["Volume mm3"]), 0.)
        expected = sorted(row["volume_mm3"] for row in trials["C3-seats"]["existing"])
        actual = sorted(float(c["Volume mm3"]) for c in checks if c["Status"] == "error")
        for a, b in zip(actual, expected, strict=True):
            self.assertAlmostEqual(a, b, places=5)

    def test_filtered_register_does_not_run_a_solver(self):
        from PySide6.QtWidgets import QApplication
        from temsim.gui.mechanical_register import MechanicalRegister

        app = QApplication.instance() or QApplication([])
        with patch.dict(os.environ, {"TEMSIM_V3_ROOT": str(Path.cwd() / "external-instrument")}):
            ui = MechanicalRegister()
            self.addCleanup(ui.close)
            ui.section.setCurrentText("Parts")
            ui.query.setText("objective_lens_excitation_coil C3_ProbeCorrector")
            self.assertEqual(ui.model.rowCount(), 3)
            self.assertIn("Resolved material spans", ui.details.toPlainText())
            ui.raw.setChecked(True)
            self.assertEqual(json.loads(ui.details.toPlainText())["key"], "objective_lens_excitation_coil")
            ui.query.setText("nonexistent_xyz")
            self.assertEqual(ui.details.toPlainText(), "")
            ui.section.setCurrentText("Fit trials")
            self.assertEqual(ui.model.rowCount(), 3)
            self.assertIsNotNone(app)
