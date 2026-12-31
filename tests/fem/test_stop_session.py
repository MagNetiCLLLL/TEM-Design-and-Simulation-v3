"""The live display may reuse only an unchanged, verified installed aperture envelope."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from tools.nanoprobe_total_field.gun_exit_cache import GunSession
from tools.nanoprobe_total_field import live_paths, stop_session as stops


class StopSessionTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(stops, "project_root", return_value=root))
        self.version = self.enterContext(patch.object(stops, "solver_source_identity", return_value="A"))
        self.config = root / "configs" / "lens.toml"
        self.config.parent.mkdir()
        self.config.write_text("z=100")
        self.full, self.preview = GunSession(root), GunSession(root, read_only=True)
        self.z = np.array([.45, .5, .6])
        self.radius = np.array([.002, .001])
        self.request = dict(rings=[dict(inner_m=.001)])
        self.build = Mock(return_value=(self.radius.copy(), None, None))
        stops.installed_radii(self.z, self.request, self.full, self.build)
        self.build.reset_mock()

    def test_preview_only_and_before_foil_edits(self):
        values = stops.installed_radii(self.z, self.request, self.preview, self.build)
        np.testing.assert_array_equal(values, self.radius)
        values[1] = 50.e-6
        np.testing.assert_array_equal(
            stops.installed_radii(self.z, self.request, self.preview, self.build), self.radius)
        self.build.assert_not_called()
        stops.installed_radii(self.z, self.request, self.full, self.build)
        self.build.assert_called_once()

    def test_geometry_grid_and_code_must_match(self):
        stops.installed_radii(self.z + .01, self.request, self.preview, self.build)
        stops.installed_radii(self.z, {}, self.preview, self.build)
        self.version.return_value = "B"
        stops.installed_radii(self.z, self.request, self.preview, self.build)
        self.version.return_value = "A"
        self.config.write_text("z=101")
        stops.installed_radii(self.z, self.request, self.preview, self.build)
        self.assertEqual(self.build.call_count, 4)

    def test_staged_data_is_checked_against_full_column_and_consumed_once(self):
        worker = object.__new__(live_paths.LivePaths)
        worker._staged = staged = Mock()
        worker._column_inputs = Mock(return_value=(self.z, self.radius))
        worker.plan = {"current_A": {"C1": 1.}}
        worker.original = (self.z, self.radius, self.radius)
        worker.column = Mock(return_value=worker.original)
        with patch.object(live_paths, "LiveColumn") as column:
            staged.result.return_value = worker._stage_column()
            column.assert_called_once_with(self.z, self.radius)
            column.return_value.prepare_field.assert_called_once_with(worker.plan["current_A"])
            worker.column.assert_not_called()
            worker._column_inputs.reset_mock()
            worker.prepare_column()
            self.assertIs(worker.bundle, column.return_value)
            staged.result.assert_called_once_with()
            column.assert_called_once()
            worker._column_inputs.assert_not_called()
            worker.column.assert_called_once_with(worker.plan["current_A"])
            worker.column.return_value = (self.z, self.radius, self.radius[::-1])
            with self.assertRaisesRegex(ValueError, "full column"):
                worker.prepare_column()
            worker._column_inputs.assert_called_once_with()

    def test_corrupt_or_truncated_radius_is_rebuilt(self):
        path, = self.preview.directory.glob("stops-*.npz")
        with np.load(path, allow_pickle=False) as file:
            data = dict(file)
        np.savez(path, **(data | dict(radius=self.radius[::-1])))
        np.testing.assert_array_equal(
            stops.installed_radii(self.z, self.request, self.preview, self.build), self.radius)
        path.write_bytes(b"PK")
        np.testing.assert_array_equal(
            stops.installed_radii(self.z, self.request, self.preview, self.build), self.radius)
        self.assertEqual(self.build.call_count, 2)
        self.assertEqual(path.read_bytes(), b"PK")
