"""Editable input capture keeps explicit references to otherwise private field bundles."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch

from temsim import input_io


class EditorArchiveTests(TestCase):
    def test_private_workpoints_do_not_displace_editor_inputs_or_selected_fields(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch("temsim.paths.CONFIG_ROOT", root))
        self.enterContext(patch.object(input_io, "MAX_INPUT_BYTES", 2048))
        modes = root / "operating_modes"
        selected = modes / "hard_edge_fem" / "nanoprobe" / "selected.csv"
        for rel, marker in (("hard_edge_fem/nanoprobe", "working-point.json"),
                            ("alternate", "profile.json")):
            directory = modes / rel
            directory.mkdir(parents=True)
            (directory / marker).write_bytes(b"{}")
            (directory / "unused.bin").write_bytes(b"x" * 3000)
            (directory / "editable.toml").write_bytes(b"mode = 1")
        selected.write_bytes(b"0,0,1")
        (modes / "thin_projector.toml").write_bytes(b"power = 1")
        (modes / "other.csv").write_bytes(b"independent")
        state = SimpleNamespace(lens_field_map_descriptors={"DL": {"source_path": str(selected)}})
        payload = input_io.capture_input_archive(state)
        self.assertEqual(len(payload["files"]), 5)
        selected.write_bytes(b"updated")
        reader = input_io.InputArchive(payload)
        self.assertEqual(reader.read(selected), b"0,0,1")
        self.assertEqual(reader.read(modes / "thin_projector.toml"), b"power = 1")
        self.assertEqual(reader.read(modes / "alternate" / "editable.toml"), b"mode = 1")
        self.assertEqual(reader.read(modes / "other.csv"), b"independent")
        self.assertFalse(reader.contains(selected.parent / "unused.bin"))
        # The portable budget still applies to a field the operator actually selected.
        selected.write_bytes(b"x" * 3000)
        with self.assertRaisesRegex(ValueError, "budget"):
            input_io.capture_input_archive(state)
