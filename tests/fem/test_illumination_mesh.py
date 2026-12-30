"""Normal B mesh identities must survive drive edits and reject topology edits."""

import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from temsim.fem import illumination_mesh as fixed, normal_default
from temsim.fem.condenser_study import study
from temsim.fem.profiles import default_fem_profile, input_file, load_profile
from temsim.paths import bundled_root
from temsim.physics.axisymmetric_cut_field import AxisymmetricCutField
from temsim.physics.condenser_geometry_study import Pack, mesh_axes
from temsim.physics.fem_column_geometry import column_grid
from tools.nanoprobe_total_field import illumination


class FixedIlluminationMeshTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())

    def test_installed_volume_and_actual_operating_grids(self):
        identity = fixed.verify_inputs(self.profile)
        self.assertEqual(identity, dict(mesh_id=fixed.MESH_ID, mesh_sha256=fixed.MESH_SHA256))
        with self.assertRaisesRegex(ValueError, "P2 mesh"):
            fixed.verify_inputs(dict(self.profile, finite_element_order=1))
        with patch.object(fixed, "load_profile", return_value={"mesh_id": fixed.MESH_ID}):
            with self.assertRaisesRegex(ValueError, "manifest"):
                fixed.lock()

    def test_normal_rejects_drift_before_launch_but_research_is_explicit(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.assertTrue(fixed.fixed_rebuild(normal_default.rebuild_manifest()))
        self.assertFalse(fixed.fixed_rebuild(root / "custom.json"))
        with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            illumination.parse_args([str(root), "--split-return", "--pitch-mm", "1"])
        explicit = illumination.parse_args([str(root), "--split", "--pitch-mm", "1"])
        self.assertEqual(explicit.pitch_mm, 1.0)
        with (patch.object(illumination, "GUN_STEP_SCALE", 1.0),
              patch.object(illumination, "prepare_population") as gun):
            with self.assertRaisesRegex(ValueError, "transport"):
                illumination.run_dual_gap(root / "new", default_fem_profile(), count=64)
            gun.assert_not_called()

    def test_same_size_shifted_column_grid_and_cathode(self):
        p = self.profile
        with np.load(input_file(p, "original_source")) as source, np.load(input_file(p, "column_table")) as table:
            z = column_grid(source["z"], .450, magnetic_z_m=table["z_m"])
        fixed.check_transport(z, .5)
        z[10] = np.nextafter(z[10], np.inf)
        with self.assertRaisesRegex(ValueError, "transport"):
            fixed.check_transport(z, .5)
        with np.load(input_file(p, "electric_fem")) as field:
            r, z = field["r"], field["z"]
        fixed.check_axes(r, z)
        r[1] = np.nextafter(r[1], np.inf)
        with self.assertRaisesRegex(ValueError, "electrode"):
            fixed.check_axes(r, z)

    def test_active_electrostatic_check_precedes_solve(self):
        axis = np.array([0., 1., 2.])
        with self.assertRaisesRegex(ValueError, "gun triangles"):
            AxisymmetricCutField(axis, axis, np.ones((3, 3), bool), np.zeros((3, 3)),
                                 mesh_check=fixed.check_gun_triangles)

    def test_element_order_and_dielectric_assignment_matter(self):
        v = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.]])
        t = np.array([[0, 1, 3], [0, 3, 2]])
        parents = np.array([0, 1])
        identity = fixed.gun_triangles(v, t, parents)
        with patch.object(fixed, "lock", return_value=dict(gun_triangles=identity)):
            fixed.check_gun_triangles(v, t, parents)
            with self.assertRaisesRegex(ValueError, "gun triangles"):
                fixed.check_gun_triangles(v, t[::-1], parents[::-1])
        with self.assertRaisesRegex(ValueError, "dielectric"):
            fixed.check_electrodes(np.zeros((2, 2), bool), dict(relative_permittivity=np.ones((1, 1)),
                                                               floating_conductors=[]))

    def test_actual_split_return_assembly_and_changed_circuit(self):
        data = study(self.profile, meshes=())
        packs = [Pack(**p) for p in data["packs_mm"]]
        sections = data["sections_local_zr_mm"]
        axes = mesh_axes(sections, packs, .5, 170.)
        fixed.check_split(data, axes, .5, 170.)
        with self.assertRaisesRegex(ValueError, "split-return"):
            fixed.check_split(data, axes, .5, 171.)
        # Change a physical interface without adding any nodes.
        sections["split_return"]["midplate"][0][0] += .01
        with self.assertRaisesRegex(ValueError, "split-return"):
            fixed.check_split(data, axes, .5, 170.)

    def test_native_rebuild_replaces_every_load_and_checks_real_connectivity(self):
        with patch.object(sys, "path", [str(bundled_root() / "tools/nanoprobe_total_field"), *sys.path]):
            from tools.nanoprobe_total_field.excitation_field import _amplitudes

        inputs = load_profile(normal_default.rebuild_manifest())
        snapshot = load_profile(input_file(inputs, "geometry_recipe"))
        snapshot["current_A"] = normal_default.settings()["current_A"]
        snapshot["current_A"]["probe_hp2_hexapole"] = 0.
        # The mechanical capture re-appends sleeves. Their IDs and shapes do not change.
        snapshot["recipe"]["solids"].reverse()
        raw = json.dumps(snapshot["recipe"], sort_keys=True).encode()
        snapshot["geometry_sha256"] = hashlib.sha256(raw).hexdigest()
        volume, meta = fixed.rebuild_mesh(snapshot, _amplitudes)
        self.assertEqual(volume, input_file(self.profile, "mesh"))
        expected = [amplitude for name in meta["winding_supports"] for _, amplitude in
                    _amplitudes(name, snapshot["recipe"]["sources"][name], snapshot["current_A"][name])]
        self.assertEqual([row["amp"] for row in meta["lifts"][1:]], expected)
        self.assertEqual(meta["lifts"][1]["amp"], 0.)
        snapshot["current_A"]["condenser_lens_2/physical-pack-1"] = .01
        with self.assertRaisesRegex(ValueError, "No 3-D winding support"):
            fixed.rebuild_mesh(snapshot, _amplitudes)
        snapshot["recipe"]["solids"].pop()
        raw = json.dumps(snapshot["recipe"], sort_keys=True).encode()
        snapshot["geometry_sha256"] = hashlib.sha256(raw).hexdigest()
        with self.assertRaisesRegex(ValueError, "geometry"):
            fixed.rebuild_mesh(snapshot, _amplitudes)
