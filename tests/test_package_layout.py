"""Integration checks for the installed package, worker paths and computation identities."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from temsim.paths import PACKAGE_ROOT


class PackageLayoutTests(unittest.TestCase):
    def test_wheel_ships_both_normal_relays_and_only_the_active_preview(self):
        root = Path(__file__).resolve().parents[1]
        with (root / "pyproject.toml").open("rb") as stream:
            data_files = tomllib.load(stream)["tool"]["setuptools"]["data-files"]
        normal = Path("docs/nanoprobe/data/normal_halo")
        previous = normal.with_name("normal_sixfold")
        share = Path("share/tem-design-simulation-v3")
        shipped = {
            (src.relative_to(root), Path(dest) / src.name)
            for dest, patterns in data_files.items()
            for pattern in patterns
            for src in root.glob(pattern)
            if any(src.is_relative_to(root / item) or Path(dest).is_relative_to(share / item)
                   for item in (normal, previous))
        }
        runtime = ("relay.json", "default_100k/proposal.json", "default_100k/result.json",
                   "default_100k/paths.npz", "default_100k/landings.npz")
        runtime += tuple("check_100k/haadf/" + name for name in (
            "si110.npz", "si110.png", "si110.json", "haadf_paths.png", "audit.json", "landings.npz",
            "particles.json", "channels/mode-1.npz", "channels/mode-2.npz", "channels/mode-3.npz"))
        expected = {normal / name for name in runtime} | {previous / "relay.json"}
        self.assertEqual(shipped, {(path, share / path) for path in expected})

    def test_fem_imports_share_the_same_implementations(self):
        from temsim import fem_lens_scan, fem_relay, joint_fem, single_electron
        from temsim.fem import lens_scan, profiles, relay, single_electron as electron

        self.assertIs(joint_fem.default_fem_profile, profiles.default_fem_profile)
        self.assertIs(fem_relay.trial_table, relay.trial_table)
        self.assertIs(fem_lens_scan.run_scan, lens_scan.run_scan)
        self.assertIs(single_electron.Emission, electron.Emission)

    def test_implementation_hashes_follow_source_not_configuration(self):
        from temsim.fem import lens_scan
        from temsim.diagnostic_electron.execution_identity import _IMPLEMENTATION_FILES
        from temsim.diagnostic_electron.field_identity import _current_interpolation_identity
        from temsim.physics.closed_gun_field import ClosedGunField

        with TemporaryDirectory() as other, patch.dict("os.environ", {"TEMSIM_V3_ROOT": other}):
            hashes = lens_scan._ray_code_identity()
            self.assertIn(lens_scan._digest(PACKAGE_ROOT / "physics/bore_interpolation.py"), hashes)
            self.assertIn(lens_scan._digest(Path(lens_scan.__file__)), hashes)
            for name in _IMPLEMENTATION_FILES:
                self.assertTrue((PACKAGE_ROOT / name).is_file(), name)
            self.assertTrue(_current_interpolation_identity(ClosedGunField))

    def test_cad_workers_are_independent_of_package_imports_and_cwd(self):
        from temsim.cad.runtime import CAD_EXPORT_WORKER, CAD_GEOMETRY_WORKER

        # The CAD interpreter need not have temsim, Qt or numerical libraries.
        with TemporaryDirectory() as temp:
            def run(worker, *args):
                return subprocess.run([sys.executable, "-I", "-S", str(worker), *args],
                                      cwd=temp, capture_output=True, text=True,
                                      timeout=20, check=True)

            self.assertIn("--help", run(CAD_EXPORT_WORKER, "--help").stdout)
            root = Path(temp)
            request = root / "request.json"
            request.write_text('{"op":"collision","pairs":[]}', encoding="utf-8")
            run(CAD_GEOMETRY_WORKER, request.name, "--response", str(root / "receipt.json"))
            result = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
            self.assertEqual(result["status"], "complete")
            self.assertEqual(result["result"], {"pairs": []})
            self.assertIn("cad_kernel.py", result["implementation_sha256"])
