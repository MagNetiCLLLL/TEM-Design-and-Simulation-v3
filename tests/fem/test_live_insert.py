"""Exercises independent drives against a direct rebuild from the same unit fields."""
import json
import unittest

import numpy as np

from temsim.fem import image_bore, image_cartridge as mc, image_column, image_drives, image_joint
from temsim.fem.live_insert import LiveInsert
from temsim.fem.projection_state import DRIVES, edit_drives, freeze_projection, held_currents, live_drives
from temsim.fem.projector_field import ProjectorField


class LiveInsertTests(unittest.TestCase):
    def setUp(self):
        self.insert = dict(
            z_mm=image_column.BAND_CENTRES.copy(),
            currents_a={k: (i+1)*.1 for i, k in enumerate(image_column.BAND_CENTRES)},
            rotation_rad=dict(HP1=0., HP2=.013, DP=.04, HX1=-.02, HX2=.03),
            cartridge_A=dict.fromkeys(mc.COILS, .17), auxiliary_hexapoles={})
        self.receipt = dict(
            validation=dict(status="PASS"), geometry={}, projection_family="wide",
            calibration=dict(mode="imaging", detector="camera", energy_ev=300000., target=50000.,
                             branch="normal-b-projection-v3", physical_objective=True,
                             image_corrector=self.insert, currents_a=dict.fromkeys(DRIVES, -11.)))
        self.held = freeze_projection(self.receipt)

    def stage(self, setting):
        entry = image_drives.manual_entry({}, setting["image_currents_a"])
        rotations = dict(self.insert["rotation_rad"], DP=entry["dp_rad"], **entry["trim_rad"])
        return dict(self.insert, currents_a=entry["insert_A"], rotation_rad=rotations,
                    winding_currents_a=entry["winding_currents_a"])

    def test_quadratures_and_main_drive_survive_a_round_trip(self):
        drives = live_drives(self.held)
        self.assertEqual(len(drives), len(DRIVES)+13)
        for label in drives:
            with self.subTest(label=label):
                changed = edit_drives(self.held, {label: -.017})
                self.assertEqual(live_drives(changed), drives | {label: -.017})
                self.assertEqual(live_drives(self.held), drives)
                measured = dict(status="MEASURED")
                manual = dict(self.receipt, validation=measured, manual_projector=True, held_projector=True)
                manual["calibration"] = dict(self.receipt["calibration"], validation=measured,
                                             image_corrector=self.stage(changed), currents_a=changed["currents_a"])
                self.assertEqual(freeze_projection(json.loads(json.dumps(manual))), changed)
        self.insert["rotation_rad"]["HP2"] += .1
        self.assertNotEqual(freeze_projection(self.receipt)["geometry_sha256"], self.held["geometry_sha256"])

    def test_unpaired_windings_and_mismatched_objective_are_rejected(self):
        for edit in ({"OL": 0.}, {"Image HP1": float("nan")}, {"Image DP": 1.}, {"Image HX1 Z": 2.}):
            with self.assertRaises(ValueError):
                edit_drives(self.held, edit)
        changed = edit_drives(self.held, {"OL": -11.01})
        with self.assertRaises(ValueError):
            held_currents(changed, mode="imaging", detector="camera", target=50000.,
                          family="wide", energy=300000., ol=-11.)
        stage = self.stage(changed)
        stage["winding_currents_a"]["DP X"] += .01
        with self.assertRaises(ValueError):
            image_drives.read(stage)
        del changed["image_currents_a"]["HX2 Y"]
        with self.assertRaises(ValueError):
            live_drives(changed)
        del self.held["image_currents_a"]
        self.assertEqual(live_drives(self.held), self.held["currents_a"])
        with self.assertRaises(ValueError):
            edit_drives(self.held, {"Image HP1": .01})

    def test_recombination_matches_full_assembly_including_bare_ol_and_skew(self):
        rng = np.random.default_rng(53)
        z, r = mc.CENTRE+np.arange(800), np.arange(41)*.25
        bare = rng.normal(size=(len(z), len(r), len(DRIVES)))
        base = ProjectorField(z, DRIVES, bare[:, 0], np.ones(len(DRIVES)),
                              {"peak_z_mm": {}, "peak_t_per_a": {}, "windows_mm": {"OL": [0., 0.]}},
                              r, bare)
        local = dict(offset_mm=np.arange(-5., 41.), bare=np.zeros((46, 4)), main=rng.normal(size=(46, 4)),
                     coils=rng.normal(size=(46, 4, len(mc.COILS))))
        names = image_joint.NAMES+image_joint.TRIMS
        # Synthetic basis for assembly equality only. No production mesh solve.
        fields = dict(names=names, z_mm=z)
        for name in ("bz_T_A", "g3_T_mm2_A", "g6_T_mm5_A"):
            fields[name] = rng.normal(size=(len(z), len(names)))
        self.insert["joint_sha256"] = image_bore.field_digest(fields)

        def assemble(setting, retained=None):
            spec = self.stage(setting)
            ol = setting["currents_a"]["OL"]
            wound = mc.apply(base, ol, spec["cartridge_A"], local, detail=False, _live_basis=retained)
            field = image_column.with_transfer(wound, ol, spec["currents_a"], joint=(fields, {}))
            field.meta["image_insert"] = spec
            amps = np.array([setting["currents_a"][k] for k in DRIVES])
            return field, field.bz_t_per_a_r @ amps, image_bore.multipoles(z, spec, fields)

        setting = self.held
        retained = dict(fields=fields, local=local, bare=bare[:, :, 0])
        installed, bz, poles = assemble(setting, retained)
        drives = live_drives(setting)
        _, profiles = retained["cartridge_profiles"]
        live = LiveInsert(installed, z, retained, drives, poles)
        self.assertIs(live.tubes, profiles)
        self.assertNotIn("cartridge_profiles", retained)
        # Transfer-only edits should rebuild one insert interval. A round
        # projector lens overlapping that interval must still reapply it.
        updated = drives | {"Image ADL": 2.}
        affected = np.zeros(len(z), bool)
        [(ix, _)] = live.rows(updated, drives, affected)
        np.testing.assert_array_equal(ix, live.round[-1][0])
        affected[ix] = True
        [(restored, _)] = live.rows(drives, drives, affected)
        np.testing.assert_array_equal(ix, restored)
        for delta in ({"Image DP X": 0., "Image HX1 Y": -.031}, {"OL": -10.997}, {"Image ADL": 2.},
                      {"P1": -.31}, {"Image HP1": 0., "Image TL12": -.93, "OL": -10.95}):
            with self.subTest(delta=delta):
                setting = edit_drives(setting, delta)
                nxt = live_drives(setting)
                updated, multipoles = live.update(drives, nxt, bz, poles)
                if updated is not None:
                    bz = updated
                if multipoles is not None:
                    poles = multipoles
                drives = nxt
                _, direct, hexes = assemble(setting)
                np.testing.assert_array_equal(bz.view(np.uint64), direct.view(np.uint64))
                np.testing.assert_array_equal(poles.view(np.uint64), hexes.view(np.uint64))
