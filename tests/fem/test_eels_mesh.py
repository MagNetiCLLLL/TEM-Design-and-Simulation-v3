"""Operating mesh integrity across the column worker and magnetic solver."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import eels_mesh, eels_volume
from tools.nanoprobe_total_field import eels_joint


class OperatingMeshTests(unittest.TestCase):
    def test_geometry_and_outer_stencil(self):
        d = eels_mesh.load()
        self.assertEqual(d["points"].shape, (1249, 2))
        self.assertEqual(d["triangles"].shape, (2234, 3))
        self.assertEqual(len(d["s"]), 321)
        self.assertTrue(np.all(np.diff(d["s"]) > 0))
        self.assertEqual(2 ** int(d["levels"]), 4096)
        self.assertEqual(len(d["ends"]), 11)
        _, area = eels_volume._gradients(d["points"], d["triangles"])
        self.assertGreater(area.min(), 0.0)
        x, y = np.broadcast_arrays(np.arange(-39.0, 40.0)[:, None], np.arange(23.0)[None, :])
        np.testing.assert_allclose(eels_mesh.interpolate(d["points"]), np.stack([x, y], axis=2), atol=1e-12)
        np.testing.assert_allclose(d["weights"].sum(axis=2), 1.0, atol=1e-12)

    def test_no_silent_mesh_fallback(self):
        with (
            tempfile.TemporaryDirectory() as root,
            patch.object(eels_mesh, "project_root", return_value=Path(root)),
        ):
            path = Path(root) / "configs/physics/fem_inputs/eels-mesh-v1.npz"
            path.parent.mkdir(parents=True)
            path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "mesh changed"):
                eels_volume.solve()
        with patch("temsim.fem.eels_magnets.inputs_sha256", return_value="changed"):
            with self.assertRaisesRegex(ValueError, "incompatible"):
                eels_volume.solve()

    def test_reuse_checks_actual_connectivity_even_after_rehashing(self):
        d = eels_mesh.load()
        data = {k: d[k] for k in ("points", "triangles", "s")}
        data["free"] = data["points"][:, 1] > 1e-8
        meta = dict(
            eels_mesh.FIXED_METADATA,
            version=eels_volume.VERSION,
            drives=eels_volume.DRIVES,
            inputs_sha256=eels_volume.inputs_sha256(),
            radius_mm=float(d["radius"]),
        )
        eels_mesh.verify(meta, data)
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "different.npz"
            for key in ("points", "triangles", "s", "free"):
                changed = dict(data)
                changed[key] = np.roll(data[key], 1, axis=0)
                report = dict(meta, digest=eels_volume._checksum(changed))
                np.savez(path, metadata=json.dumps(report), **changed)
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, "fixed EELS mesh"):
                    eels_volume.read(path, require_fixed=True)
        for key in ("subdivisions", "mesh_id", "blas_threads", "section_scale", "mesh_sha256"):
            with self.subTest(key=key):
                self.assertFalse(eels_mesh.is_fixed(dict(meta, **{key: None})))

    def test_research_overrides_are_explicit(self):
        for options in (dict(scale=1), dict(threads=2), dict(section_scale=2.5)):
            with self.assertRaisesRegex(ValueError, "fixed"):
                eels_volume.solve(**options)
        with tempfile.TemporaryDirectory() as root, patch("sys.stderr"):
            for key, val in (("--scale", "1"), ("--section-scale", "2.5")):
                with patch("sys.argv", ["eels_joint", str(Path(root) / "output"), key, val]):
                    with self.assertRaises(SystemExit) as error:
                        eels_joint.main()
                    self.assertEqual(error.exception.code, 2)

    def test_incompatible_reuse_stops_before_gun(self):
        with tempfile.TemporaryDirectory() as root, patch.object(eels_joint, "limit_worker"):
            path = Path(root) / "other.npz"
            data = {"s": np.arange(4)}
            meta = dict(
                version=eels_volume.VERSION,
                drives=eels_volume.DRIVES,
                mesh_id="experimental",
                inputs_sha256=eels_volume.inputs_sha256(),
                digest=eels_volume._checksum(data),
            )
            np.savez(path, metadata=json.dumps(meta), **data)
            with (
                patch("sys.argv", ["eels_joint", str(Path(root) / "out"), "--field", str(path)]),
                patch("tools.nanoprobe_total_field.eels_column.run_column") as launch,
            ):
                with self.assertRaisesRegex(ValueError, "fixed 3D"):
                    eels_joint.main()
                launch.assert_not_called()
