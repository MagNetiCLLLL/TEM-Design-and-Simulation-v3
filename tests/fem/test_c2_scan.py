"""Check a separate linear C2 solve against an unexcited reference winding."""

import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from temsim.fem.lens_scan_fields import C2_RESPONSE, c2_reference, current_scan_field, lens_currents, retune_table


class C2ScanTests(unittest.TestCase):
    def setUp(self):
        workspace = tempfile.TemporaryDirectory()
        self.addCleanup(workspace.cleanup)
        self.root = Path(workspace.name)
        c2 = "condenser_lens_2/physical-pack-1"
        currents = {"condenser_lens_1/physical-pack-0": -8., c2: 0.}
        self.profile = {
            "current_A": currents, "solution_sha256": "baseline",
            "refinement": {"magnetic": {"relative_residual": 2e-7}},
            "assets": {key: {"sha256": key} for key in (
                "winding_basis", "starting_refinement", "table_receipt", "gun_manifest",
                "column_manifest", "recording_manifest")},
        }
        def register(key, path):
            self.profile["assets"][key] = {
                "path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}

        for key, data in (
            ("geometry_recipe", dict(recipe=dict(sources={k: {"kind": "round"} for k in currents}),
                                     current_A=currents)),
            ("solution_receipt", dict(mesh_sha256="baseline-mesh", relative_residual=1e-13)),
        ):
            path = self.root / (key + ".json")
            path.write_text(json.dumps(data), encoding="utf-8")
            register(key, path)
        self.baseline = np.arange(12.).reshape(4, 1, 1, 3)
        for kind in ("gun", "column"):
            path = self.root / (kind + ".npz")
            np.savez(path, field_sha="baseline", polar_field_T=self.baseline)
            register(kind + "_table", path)
        self.response = np.full_like(self.baseline[1:3], 7.)
        self.file = self.root / "c2-unit-field.npz"
        np.savez(self.file, component=self.response)
        self.unit = dict(
            schema=C2_RESPONSE, reference=c2_reference(self.profile), winding=c2,
            mesh_sha256="unit-mesh", solution_sha256="unit-solution", relative_residual=1e-11,
            window={"source": c2}, basis_sha256=hashlib.sha256(self.file.read_bytes()).hexdigest(),
            contribution=dict(current_a=1., column=dict(key="component", start=1, stop=3)),
        )

    def install(self):
        self.file.with_suffix(".json").write_text(json.dumps(self.unit), encoding="utf-8")

    def test_no_response_or_different_reference_excludes_c2(self):
        self.assertEqual(lens_currents(self.profile), {"condenser_lens_1": -8.})
        self.install()
        self.profile["assets"]["starting_refinement"]["sha256"] = "different"
        self.assertNotIn("condenser_lens_2", lens_currents(self.profile))

    def test_zero_and_both_signed_currents(self):
        self.install()
        self.assertEqual(lens_currents(self.profile)["condenser_lens_2"], 0.)
        identities = set()
        for value in (0., -.05, .05):
            field = current_scan_field(self.profile, "condenser_lens_2", value)
            identities.add(field["solution_sha256"])
            expected = self.baseline.copy()
            expected[1:3] += value * self.response
            for kind in ("gun", "column"):
                table = retune_table(self.profile, field, kind)
                np.testing.assert_array_equal(table["polar_field_T"], self.baseline if kind == "gun" else expected)
                self.assertEqual(str(table["field_sha"]), field["solution_sha256"])
        self.assertEqual(len(identities), 3)
        self.assertIn("baseline", identities)

    def test_changed_basis_after_selection_is_rejected(self):
        self.install()
        field = current_scan_field(self.profile, "condenser_lens_2", .1)
        np.savez(self.file, component=2. * self.response)
        self.assertEqual(lens_currents(self.profile), {"condenser_lens_1": -8.})
        with self.assertRaisesRegex(ValueError, "checksum"):
            retune_table(self.profile, field, "column")
