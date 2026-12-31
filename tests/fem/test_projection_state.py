"""The relay is a column control. A new incident population never selects new drives."""
from copy import deepcopy
import unittest
from unittest.mock import patch

from temsim.fem.projection_state import freeze_projection, held_currents
from temsim.fem.projector import _normal_settings


class ProjectionStateTests(unittest.TestCase):
    def setUp(self):
        self.args = dict(mode="imaging", detector="camera", target=10000, family="wide",
                         energy=300000., ol=-11.)
        self.data = dict(
            projection_family="wide", illumination_mode="micro_probe",
            geometry=dict(detector="camera", stops=[]), validation=dict(status="PASS"),
            calibration=dict(mode="imaging", detector="camera", energy_ev=300000., target=10000,
                             currents_a=dict(P1=-4., DL=1., P2=2., IL=-3., OL=-11.),
                             image_corrector=dict(currents_a=dict(HP1=.003))))

    def test_only_settings_survive_an_illumination_edit(self):
        held = freeze_projection(self.data)
        self.data.update(illumination_mode="nano_probe", incident_sha256="new", detector_rays=0)
        self.assertEqual(held, freeze_projection(self.data))
        self.assertEqual(held_currents(held, **self.args), [-11., 1., -3., -4., 2.])
        for key, value in dict(family="standard", detector="flu_screen", mode="diffraction",
                               energy=200000., ol=1., target=100000).items():
            with self.subTest(key=key), self.assertRaises(ValueError):
                held_currents(held, **{**self.args, key: value})
        for key in ("geometry", "camera_adapter", "sa_mount"):
            self.assertNotEqual(held, freeze_projection(dict(self.data, **{key: {"modified": True}})))
        self.data["calibration"]["image_corrector"]["currents_a"]["HP1"] *= 2.
        self.assertNotEqual(held, freeze_projection(self.data))
        self.data["calibration"]["currents_a"]["DL"] = 7.
        self.assertEqual(held["currents_a"]["DL"], 1.)

    def test_reject_untrusted_drives_and_failed_checks(self):
        for drives in ({}, dict(self.data["calibration"]["currents_a"], P2=float("nan"))):
            changed = deepcopy(self.data)
            changed["calibration"]["currents_a"] = drives
            with self.assertRaises(ValueError):
                freeze_projection(changed)
        with self.assertRaises(ValueError):
            freeze_projection(dict(self.data, validation=dict(status="FAIL")))
        with self.assertRaises(ValueError):
            held_currents({"currents_a": None}, **self.args)

    def test_manual_wave_transfer_requires_two_conjugacy_checks(self):
        from temsim.fem.projection_state import receiver_transfer_supported
        for mode, check, pencil in (("imaging", "b_mm", "b_norm_mm"), ("diffraction", "a", "a_norm")):
            with self.subTest(mode=mode):
                row = dict(manual_projector=True, validation=dict(status="MEASURED"),
                           calibration=dict(mode=mode, validation=dict(status="MEASURED")))
                row["validation"][pencil] = row["calibration"]["validation"][check] = 0.
                self.assertTrue(receiver_transfer_supported(row))
                row["validation"][pencil] = 1.
                self.assertFalse(receiver_transfer_supported(row))
                row["validation"][pencil] = 0.
                row["calibration"]["validation"][check] = 1.
                self.assertFalse(receiver_transfer_supported(row))

    def test_session_insert_digest_order_and_mesh_are_verified(self):
        from tempfile import TemporaryDirectory
        import numpy as np
        from temsim.fem import image_bore, image_cartridge, image_joint, projector_mesh, projector_session

        lock = {"insert": {"geometry": "motor"}}
        identity = dict(mesh_id="current", connectivity_sha256="test")
        self.assertIsNone(projector_session.session_file(identity))
        with TemporaryDirectory() as folder, projector_session.local_basis(folder), patch(
                "temsim.calculation_manifest.solver_source_identity", return_value="worker") as solver:
            path = projector_session.session_file(identity)
            self.assertNotEqual(path, projector_session.session_file(dict(identity, connectivity_sha256="other")))
            solver.return_value = "updated"
            self.assertNotEqual(path, projector_session.session_file(identity))
            self.assertIsNone(projector_session.read_basis(path, lock))
            fields = dict(names=np.array(image_joint.NAMES+image_joint.TRIMS), z_mm=np.arange(10.),
                          bz_T_A=np.zeros(10), g3_T_mm2_A=np.ones(10), g6_T_mm5_A=np.ones(10))
            local = {key: np.ones(10) for key in ("offset_mm", "coils", "main", "bare", "round_bz", "dp_bz")}
            info = dict(local_sha256=image_cartridge.local_digest(local), bore_sha256=image_bore.field_digest(fields))
            projector_session.write_basis(path, fields, info, local)
            with patch.object(projector_mesh, "verify_transfer") as verify:
                cached = projector_session.read_basis(path, lock)
                verify.assert_called_once_with(info, lock["insert"])
                self.assertEqual(cached[1], info)
                for field, value in fields.items():
                    self.assertEqual(value.tobytes(), cached[0][field].tobytes())
                verify.side_effect = ValueError("partition changed")
                self.assertIsNone(projector_session.read_basis(path, lock))
                verify.side_effect = None
                path.write_bytes(path.read_bytes()[:100])
                self.assertIsNone(projector_session.read_basis(path, lock))
                local["coils"][0] = -1.
                projector_session.write_basis(path, fields, info, local)
                self.assertIsNone(projector_session.read_basis(path, lock))
                local["coils"][0] = 1.
                fields["names"] = fields["names"][::-1]
                projector_session.write_basis(path, fields, info, local)
                self.assertIsNone(projector_session.read_basis(path, lock))

    @patch("temsim.fem.normal_default.check_dual_gap")
    @patch("temsim.fem.projection_state.on_b_column", return_value=True)
    def test_installed_relays_use_the_same_tables_for_both_illuminations(self, *_):
        for family in ("standard", "wide"):
            for mode, receiver, target in (("imaging", "camera", 10000), ("imaging", "flu_screen", 50000),
                                           ("diffraction", "camera", 50.), ("diffraction", "flu_screen", 50.)):
                def setting(source, geometry, current):
                    plan = dict(mode=source, geometry=geometry, lenses_A={"C2": current})
                    return _normal_settings({}, {"illumination": plan}, mode, receiver, target,
                                            -11.961822103187144, 300000., projection_family=family)[1]
                with self.subTest(family=family, mode=mode, receiver=receiver):
                    baseline = setting("nano_probe", "split_return", -1.013)
                    self.assertEqual(baseline, setting("nano_probe", "split_return", -1.02))
                    self.assertEqual(baseline, setting("micro_probe", "split", -7.19))
