"""Small serial fixtures for qualification receipts. Never replay fields or use saved reports."""
import csv
import gzip
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from temsim.cad.qualification import SCHEMA, changed_sources, generate, source_fingerprints


def _fit(variant, rows, geometry):
    key = next(iter(rows))
    return [dict(variant=variant, key=key, peer_key="pole", check="spacing", status="review",
                 detail="=formula", nominal_mm=.04, margin_mm=-.01, engagement_mm=5., lever_mm=2.5,
                 projection_radius_mm=15., support_trial={"margin_mm": .005},
                 scenarios=[dict(name="small", margin_mm=.01), dict(name="combined", margin_mm=-.01)])]


def _vacuum(assembly):
    joints = [dict(contact="separated", radial_overlap_mm=-1.5)]
    return dict(status="review", detail="Nominal only", bore_count=4, liner_count=8,
                physical_liner_count=3, join_count=1, unsupported_join_count=1,
                component_join_count=0, max_radial_gap_mm=1.5, minimum_bore_id_mm=4.,
                minimum_tube_wall_mm=.6, start_z_mm=0., end_z_mm=1200.,
                filter_handoff=False, slot_count=2, tube_restrictions=[], unverified_supports=[],
                joins=joints, findings=["Review"])


def _catalog(*, visit_assembly):
    for blanker in (True, False):
        modules = [("gun", "gun/FEG.toml")]
        if blanker:
            modules.append(("beam_blanker", "beam_blanker/Blanker.toml"))
        modules.extend([("column", "column/B.toml"), ("project_and_recording_system", "recording/R.toml")])
        visit_assembly(SimpleNamespace(selected_module_paths=modules))
    return None, SimpleNamespace(module_count=5, assembly_count=2)


class QualificationTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name) / "configs/instruments"
        (self.root / "column").mkdir(parents=True)
        (self.root / "catalog.toml").write_text(
            'column_variants = [{file="column/B.toml"},{file="column/A.toml"}]\n', encoding="utf-8")
        for key in ("A", "B"):
            (self.root / f"column/{key}.toml").write_bytes(b"schema = 1\r\n")
        self.dest = Path(temp.name) / "reports"
        self.enterContext(patch("temsim.manifest_editor.ManifestEditor.load_audited_catalog", side_effect=_catalog))
        self.enterContext(patch("temsim.cad.corrector_fits.assess_corrector", side_effect=_fit))
        self.vacuum = self.enterContext(patch("temsim.cad.vacuum_continuity.check_continuity", side_effect=_vacuum))
        self.read = self.enterContext(patch("temsim.module_manifest.read_document",
            side_effect=lambda path: dict(parts=[dict(key=path.stem)], geometry={})))

    def test_variants_csv_gzip_and_repeated_fresh_export(self):
        data = generate(self.dest, root=self.root)
        self.assertEqual(data["schema"], SCHEMA)
        self.assertEqual(data["summary"]["slot_count"], 4)
        self.assertEqual([row["variant"] for row in data["corrector"]], ["A", "B"])
        self.assertEqual(self.read.call_count, 2)
        self.assertEqual(self.vacuum.call_count, 2)
        with gzip.open(self.dest / "Fits.json.gz", "rt", encoding="utf-8") as compressed:
            self.assertEqual(json.load(compressed), data)
        with (self.dest / "Corrector.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            fit = next(csv.DictReader(csv_file))
            self.assertEqual(fit["Combined margin mm"], "-0.01")
            self.assertEqual(fit["Trial margin mm"], "0.005")
            self.assertEqual(fit["Detail"], "'=formula")
        with (self.dest / "Vacuum.csv").open(encoding="utf-8-sig", newline="") as csv_file:
            rows = list(csv.DictReader(csv_file))
            self.assertEqual({item["Optional blanker"] for item in rows}, {"Blanker", "None"})
            self.assertEqual(json.loads(rows[0]["Join details"])[0]["contact"], "separated")
        other = self.dest.parent / "another"
        generate(other, root=self.root)
        self.assertEqual(self.read.call_count, 4)
        for path in self.dest.iterdir():
            self.assertEqual(path.read_bytes(), (other / path.name).read_bytes())
        with self.assertRaises(FileExistsError):
            generate(self.dest, root=self.root)

    def test_line_endings_linked_files_and_working_points(self):
        sources = self.root.parent / "subassemblies"
        sources.mkdir()
        child = sources / "sample_stage.toml"
        child.write_bytes(b"sample = 1\n")
        report = dict(sources=source_fingerprints(self.root))
        (self.root / "column/A.toml").write_bytes(b"schema = 1\n")
        (self.root.parent / "operating_modes").mkdir()
        (self.root.parent / "operating_modes/new.toml").write_bytes(b"test=1")
        self.assertEqual(changed_sources(report, self.root), [])
        child.write_bytes(b"sample = 2\n")
        (self.root / "column/B.toml").unlink()
        (self.root / "column/C.toml").write_bytes(b"new=1")
        self.assertEqual(changed_sources(report, self.root),
                         ["../subassemblies/sample_stage.toml", "column/B.toml", "column/C.toml"])

    def test_mid_run_change_rejects_entire_publication(self):
        def altered(assembly):
            (self.root / "column/A.toml").write_bytes(b"schema = 2\n")
            return _vacuum(assembly)
        self.vacuum.side_effect = altered
        with self.assertRaisesRegex(RuntimeError, "column/A.toml"):
            generate(self.dest, root=self.root)
        self.assertFalse(self.dest.exists())
