"""Regression checks on projector inputs, ordered cells and stored provenance."""
from copy import deepcopy
from dataclasses import replace
import json
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import image_cartridge as mc, projector as pj, projector_field as pf, projector_mesh as pm
from temsim.fem.profiles import default_fem_profile, load_profile


class ProjectorMeshTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lock = pm.load()
        cls.profile = load_profile(default_fem_profile())
        cls.recipe = pf._extract(cls.profile)[-1]
        cls.mounted = mc.geometry(.12678343, .65, .055)
        cls.bare = mc.geometry(.12678343, .65, .055, installed=False)

    def test_original_partitions_and_actual_assembly_order(self):
        spec = json.loads(self.recipe)
        packs = [[pf.Pack(**p) for p in spec["packs"][name]] for name in pf.LENSES]
        r, z = pf._partition(spec, packs, .5, 170.)
        for key, actual in (("r_m", r), ("z_m", z), ("insert_r_mm", self.mounted.r),
                            ("insert_z_mm", self.mounted.z), ("insert_theta_rad", self.mounted.theta)):
            np.testing.assert_array_equal(self.lock[key], actual)
        mesh = pf.prepared_mesh(tuple(r), tuple(z))
        def verify(m):
            return pm.verify_round(self.lock, m, self.recipe, pf.LENSES, .5, 170.)
        self.assertEqual(verify(mesh)["elements"], 369520)
        for changed in (replace(mesh, triangles=mesh.triangles[::-1]), replace(mesh, free=mesh.free[::-1])):
            with self.assertRaisesRegex(ValueError, "connectivity"):
                verify(changed)
        info = pm.verify_insert(self.lock, self.mounted, self.bare)
        self.assertEqual(info["grid_r_theta_z"], [91, 19, 1230])
        self.assertEqual(info["unknowns"], 3935740)

    def test_same_dimensions_cannot_hide_changed_partitions_or_source_order(self):
        mesh = self.mounted
        border = dict(mesh.border, HP2=mesh.border["HP2"][::-1])
        packs = dict(reversed(list(mesh.packs.items())))
        mu = self.bare.mu.copy()
        mu[1, 2] += 1.
        for a, b in ((replace(mesh, border=border), self.bare),
                     (replace(mesh, packs=packs), self.bare),
                     (mesh, replace(self.bare, mu=mu)),
                     (replace(mesh, theta=np.nextafter(mesh.theta, np.inf)), self.bare)):
            with self.assertRaisesRegex(ValueError, "mesh"):
                pm.verify_insert(self.lock, a, b)

    def test_fail_before_solving_with_different_geometry_or_pitch(self):
        with patch.object(mc.joint, "sector_solve", side_effect=AssertionError("started solving")):
            for kwargs in (dict(angle=.12678344), dict(pitch=.035), dict(refined=True), dict(dense_tail=False)):
                with self.assertRaisesRegex(ValueError, "mesh"):
                    mc.coupled(**kwargs)
        with self.assertRaisesRegex(ValueError, "experimental_mesh"):
            pj.solve_projector(self.profile, {}, "imaging", "camera", pitch_mm=.375)
        with patch.object(pm, "MESH_SHA256", "invalid"):
            with self.assertRaisesRegex(ValueError, "archive"):
                pm.load()

    def test_regular_and_eels_receipts_bind_the_same_two_grids(self):
        insert = self.lock["insert"]
        mesh = pm._identity(self.lock["round"])
        info = dict(mesh=pm._identity(insert), grid_r_theta_z=insert["grid_r_theta_z"],
                    unknowns=insert["unknowns"], sample_mm=insert["sample_mm"], anti=insert["anti"],
                    periodic=insert["periodic"], scale=.65, pitch_mm=.055, hp2_rad=.12678343,
                    shield=True, auxiliary=True, dense_fringe=True, dense_tail=True, padding_mm=800.,
                    bore_sha256="bore", local_sha256="local", hardware=mc.hardware())
        corrector = dict(joint_sha256="bore", local_sha256="local", cartridge_A={"I01": 0.},
                         rotation_rad=dict(HP2=.12678343), joint_scale=.65)
        field = dict(mesh=mesh, transfer_fem=info, image_insert=corrector,
                     post_objective=dict(local_sha256="local", hardware=mc.hardware()),
                     section_sha256=mesh["section_sha256"], basis_sha256="axis", radial_basis_sha256="radial")
        regular = dict(field=field, calibration=dict(image_corrector=corrector, currents_a={}))
        relay = dict(mesh=mesh, transfer_fem=info, image_corrector=corrector,
                     field_sha256="radial", currents_a={})
        pm.verify_receipt(regular)
        pm.verify_receipt(relay)
        old_relay = {key: relay[key] for key in ("field_sha256", "image_corrector", "currents_a")}
        self.assertEqual(pm.compare_solution(old_relay, relay), "radial")
        legacy = deepcopy(regular)
        del legacy["field"]["mesh"]["mesh_id"]
        with self.assertRaisesRegex(ValueError, "mesh_id"):
            pm.verify_receipt(legacy)
        self.assertEqual(pm.compare_solution(legacy, regular), "radial")
        legacy["field"]["radial_basis_sha256"] = "changed"
        with self.assertRaisesRegex(ValueError, "radial_basis"):
            pm.compare_solution(legacy, regular)
        for target, key in (("mesh", "connectivity_sha256"), ("transfer_fem", "mesh"),
                            ("transfer_fem", "anti"), ("image_corrector", "joint_sha256"),
                            ("transfer_fem", "hardware"), ("image_corrector", "rotation_rad")):
            altered = deepcopy(relay)
            del altered[target][key]
            with self.assertRaisesRegex(ValueError, "mesh"):
                pm.verify_receipt(altered)
