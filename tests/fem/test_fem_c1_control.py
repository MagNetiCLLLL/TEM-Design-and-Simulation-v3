"""Integration checks for the two installed Hard-Edge FEM working points."""

from pathlib import Path
import unittest

import numpy as np

from temsim.fem.ray_paths import load_fem_ray_paths
from temsim.fem.profiles import (default_c1_fem_profile, default_fem_profile, fem_aperture_openings,
                              input_file, load_profile, validate_active_fem_profile, validate_gun_handoff)
from temsim.paths import OPERATING_MODE_CONFIG_ROOT
from temsim.physics.joint_fem_column import POLAR_INTERPOLATION


class C1ControlTests(unittest.TestCase):
    def test_packaged_control_is_a_matched_aperture_comparison(self):
        root = OPERATING_MODE_CONFIG_ROOT / "hard_edge_fem"
        self.assertEqual(default_fem_profile(), root / "nanoprobe/working-point.json")
        self.assertEqual(default_c1_fem_profile(), root / "c1-aperture-control/working-point.json")
        base = load_profile(default_fem_profile())
        control = load_profile(default_c1_fem_profile())
        validate_active_fem_profile(control)
        validate_gun_handoff(control)
        for key in control["assets"]:
            with self.subTest(asset=key):
                input_file(control, key)
                self.assertFalse(Path(control["assets"][key]["path"]).is_absolute())
        for key in ("current_A", "solution_sha256", "source_phase_current_sha256"):
            self.assertEqual(control[key], base[key])
        self.assertNotEqual(control["electrode_request_sha256"], base["electrode_request_sha256"])
        excitation = load_profile(input_file(base, "excitation"))
        self.assertEqual(load_profile(input_file(control, "excitation")),
                         dict(excitation, c1_aperture_diameter_um=300.))
        electrodes = load_profile(input_file(control, "electrodes"))
        self.assertEqual(electrodes["request_sha256"], control["electrode_request_sha256"])
        self.assertEqual(electrodes["file_sha256"], control["assets"]["electric_fem"]["sha256"])
        self.assertEqual(fem_aperture_openings(electrodes["request"]), {
            "c1_aperture_um": 300., "c2_aperture_um": base["c2_aperture_um"],
            "c3_aperture_um": base["c3_aperture_um"],
        })
        mesh = load_profile(input_file(control, "mesh_recipe"))
        self.assertEqual(mesh["excitation_sha256"], control["assets"]["excitation"]["sha256"])
        self.assertEqual(mesh["sha256"], control["assets"]["mesh"]["sha256"])

    def test_control_has_its_own_trace_and_landings(self):
        control = load_profile(default_c1_fem_profile())
        for key in ("result", "ray_paths", "specimen", "specimen_data", "gun_sampling_check"):
            self.assertEqual(input_file(control, key).parent, default_c1_fem_profile().parent)
        rays = load_fem_ray_paths(control)
        result = load_profile(input_file(control, "result"))
        self.assertEqual(result["column_interpolation"], POLAR_INTERPOLATION)
        self.assertAlmostEqual(result["geometric_probe"]["d95_nm"], 1000 * result["D95_um"])
        check = load_profile(input_file(control, "gun_sampling_check"))
        self.assertEqual(check["handoff_count"], result["gun_exit"])
        for table in ("gun_table", "column_table"):
            self.assertEqual(check[f"handoff_{table}_sha256"], control["assets"][table]["sha256"])
        with np.load(input_file(control, "specimen_data")) as data:
            self.assertEqual(len(data["source_ids"]), result["sample"])
            self.assertAlmostEqual(data["current_nA"].sum(), result["sample_nA"])
            self.assertTrue(np.isin(rays.source_ids[rays.groups == 3], data["source_ids"]).all())
