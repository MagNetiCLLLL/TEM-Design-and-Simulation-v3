"""Synthetic, byte-exact replay of related compressed EELS histories."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from temsim.fem import eels_archive as archive


class EELSArchiveTests(TestCase):
    def setUp(self):
        self.tmp = Path(self.enterContext(TemporaryDirectory()))
        self.bundle = self.tmp / "bundle"
        self.runs = [self.tmp / "high", self.tmp / "survey"]
        shared = np.random.default_rng(1249).normal(size=(6000, 4))
        for i, run in enumerate(self.runs):
            run.mkdir()
            file = run / "electrons.npz"
            np.savez_compressed(file, pixel=np.arange(i * 500), entrance=shared, counts=[i])
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            (run / "result.json").write_text(json.dumps({"sha256": digest}), encoding="utf8")

    def test_round_trip_preserves_digests_and_shares_shifted_members(self):
        with patch.object(archive, "_PART", 16384):
            archive.pack(self.bundle, self.runs)
            chunks = [p.stat().st_size for p in (self.bundle / "chunks").iterdir()]
            self.assertLessEqual(max(chunks), 16384)
            self.assertLess(sum(chunks), 0.55 * sum((r / "electrons.npz").stat().st_size for r in self.runs))
            for run in self.runs:
                packed = self.bundle / run.name
                file = packed / "electrons.npz"
                self.assertFalse(file.exists())
                meta = json.loads((packed / "result.json").read_bytes())
                with archive.open_electrons(file) as restored:
                    self.assertEqual(hashlib.file_digest(restored, "sha256").hexdigest(), meta["sha256"])
                    restored.seek(0)
                    self.assertEqual(restored.read(), (run / file.name).read_bytes())
                    restored.seek(0)
                    with np.load(restored, allow_pickle=False) as packet:
                        self.assertEqual(packet["entrance"].shape, (6000, 4))
                self.assertFalse(file.exists())
        with self.assertRaises(FileExistsError):
            archive.pack(self.bundle, self.runs)

    def test_rejects_corrupt_receipts_chunks_and_untrusted_paths(self):
        archive.pack(self.bundle, self.runs)
        packed = self.bundle / "high"
        file = packed / "electrons.npz"
        index = packed / "electrons.parts.json"
        data = json.loads(index.read_bytes())
        blob = self.bundle / "chunks" / (data["parts"][0] + ".bin")
        blob.write_bytes(b"broken")
        with self.assertRaises(ValueError):
            archive.open_electrons(file)
        for bad in ("../outside", "C:/unexpected", "x" * 64, 4):
            data["parts"][0] = bad
            index.write_text(json.dumps(data), encoding="utf8")
            with self.assertRaises(ValueError):
                archive.open_electrons(file)
        file.write_bytes(b"direct")
        with archive.open_electrons(file) as direct:
            self.assertEqual(direct.read(), b"direct")
        (self.runs[0] / "result.json").write_text('{"sha256":"bad"}', encoding="utf8")
        with self.assertRaises(ValueError):
            archive.pack(self.tmp / "other", self.runs)
