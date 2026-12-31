"""Integration checks for the installed package, worker paths and computation identities."""

import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from temsim.paths import PACKAGE_ROOT


class PackageLayoutTests(unittest.TestCase):
    def test_wheel_ships_normal_inputs_without_archived_normal_results(self):
        root = Path(__file__).resolve().parents[1]
        with (root / "pyproject.toml").open("rb") as stream:
            data_files = tomllib.load(stream)["tool"]["setuptools"]["data-files"]
        normal = Path("docs/nanoprobe/data/normal_halo")
        inputs = {Path("configs/physics") / name for name in ("fem_normal.json", "fem_rebuild_inputs.json")}
        manifest = json.loads((root / "configs/physics/fem_rebuild_inputs.json").read_text(encoding="utf-8"))
        inputs.update(Path(row["path"]) for row in manifest["assets"].values())
        inputs.update(Path("configs/physics/fem_inputs/mg-source-v1") / name
                      for name in ("controller.json", "response.npz"))
        self.assertTrue(all(path.is_relative_to("configs/physics") for path in inputs))
        share = Path("share/tem-design-simulation-v3")
        shipped = {
            (src.relative_to(root), Path(dest) / src.name)
            for dest, patterns in data_files.items()
            for pattern in patterns
            for src in root.glob(pattern)
            if any(src.is_relative_to(root / item) or Path(dest).is_relative_to(share / item)
                   for item in (normal, *inputs))
        }
        self.assertEqual(shipped, {(path, share / path) for path in inputs})

    def test_default_rebuild_requires_only_physical_inputs(self):
        root = PACKAGE_ROOT.parents[1]
        worker = root / "tools/nanoprobe_total_field/rebuild.py"
        with TemporaryDirectory() as tmp:
            instrument = Path(tmp)
            for name in ("physics", "instruments", "materials", "sources", "subassemblies",
                         "environments", "detectors", "specimens", "specimen_supports"):
                shutil.copytree(root / "configs" / name, instrument / "configs" / name)
            env = dict(os.environ, TEMSIM_V3_ROOT=tmp, PYTHONPATH=str(root / "src"))
            work = instrument / "solve"
            run = subprocess.run([sys.executable, str(worker), str(work), "--prepare-only"],
                                 env=env, cwd=tmp, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stderr)
            self.assertIn("Electrode grid", run.stdout)
            settings = json.loads((instrument / "configs/physics/fem_normal.json").read_text(encoding="utf-8"))
            excitation = json.loads((work / "excitation.json").read_text(encoding="utf-8"))
            self.assertEqual(excitation["static_currents_A"], settings["current_A"])
            self.assertEqual(excitation["c2_aperture_diameter_um"], settings["c2_aperture_um"])
            for name in ("working-point.json", "result.json", "landings.npz"):
                self.assertFalse((work / name).exists())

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
