"""End-to-end option round-trips for signed currents on the active FEM column."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from PySide6.QtWidgets import QApplication, QDialog

from temsim.fem import normal_default as normal
from temsim.fem.illumination import LENSES, packs, read_lenses, set_lenses
from temsim.fem.illumination_mesh import MESH_ID, MESH_SHA256
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.gui.fem_live_drives import live_illumination_currents, live_illumination_options
from temsim.gui.illumination_controls import FEMIlluminationDialog, normal_b_options, tem_b_options
from temsim.gui.joint_fem_page import JointFEMPage
from tests.fem.test_normal_default import make_trace
from tools.nanoprobe_total_field.illumination import parse_args


class LiveIlluminationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.manifest = default_fem_profile()
        cls.profile = load_profile(cls.manifest)

    def _fixture(self, *, micro=False, mg=False, manual=False):
        folder = Path(self.enterContext(TemporaryDirectory()))
        report = make_trace(folder, self.profile, dual_gap=True)
        plan = report["illumination"]
        plan.update(seed=2026, count=1024, mesh_lock=dict(mesh_id=MESH_ID, mesh_sha256=MESH_SHA256))
        report["emitted"] = plan["count"]
        base = plan["current_A"]
        trims = {"C1": -7.600000000000183} if manual else {}
        if micro:
            base = {k: v if k.partition("/")[0] in LENSES.values() else 0. for k, v in base.items()}
            plan.update(mode="micro_probe", geometry="split", tem_b=True,
                        round_only=True, pencil={"edge_mrad": 1.8 if manual else 1.e-9})
            if manual:
                plan.update(condenser_base_A=read_lenses(base), condenser_overrides_A=trims)
            options = tem_b_options(plan["count"], plan["seed"], trims)
        else:
            if mg:
                base = normal.mg_relay(self.profile)["current_A"]
                plan["trimmed_from" if manual else "relay_id"] = normal.MG_RELAY
            probe = {"qpolx": .01750000000012345, "TL12": -90.91000000000014} if manual else {}
            options = normal_b_options(plan["count"], plan["seed"], trims, probe, regulated=mg)
            if manual:
                base["qpolx"] = probe["qpolx"]
                base = set_lenses(base, {"TL12": probe["TL12"]})
        plan["current_A"] = set_lenses(base, trims)
        plan["lenses_A"] = read_lenses(plan["current_A"])
        mode = plan["mode"]
        return SimpleNamespace(_active=True, total_field_manifest=self.manifest, output=folder,
                               ray_paths=object(), _trial_options=(mode, options), result=report,
                               profile=self.profile, _outdated_profiles=set(),
                               _illumination_settings={(self.manifest, mode): (plan, tuple(options))})

    def test_accepted_page_binds_real_field_names_and_only_changes_requested_lens(self):
        page = JointFEMPage()
        self.addCleanup(page.close)
        self.addCleanup(page.shutdown)
        page._active = True
        page.total_field_manifest = self.manifest
        page.profile = self.profile
        page.projector.mode.setCurrentIndex(3)
        folder = Path(self.enterContext(TemporaryDirectory()))
        make_trace(folder, self.profile, dual_gap=True)
        page._show_illumination(folder, normal.MODE, normal.dual_gap_options())
        drives = live_illumination_currents(page)
        self.assertEqual(set(drives), set(LENSES) | set(normal.PROBE_TRIMS.values()))
        mode, opts = live_illumination_options(page, {"C2": -1.016})
        args = parse_args(["trial", *opts])
        self.assertEqual((mode, args.mode, args.current), (normal.MODE, [normal.MODE], [("C2", -1.016)]))
        self.assertFalse(args.probe_current or args.focus_lens)
        self.assertEqual((args.count, args.seed, args.aperture_um), (100000, 1249, 100.))
        self.assertEqual(live_illumination_currents(page), drives)
        page._active = False
        self.assertFalse(live_illumination_currents(page))

    def test_manual_nano_keeps_probe_relay_and_source_on_edits_and_dialog_round_trip(self):
        for mg in (False, True):
            with self.subTest(regulated=mg):
                page = self._fixture(mg=mg, manual=True)
                plan = page.result["illumination"]
                snapshot = deepcopy(plan)
                self.assertEqual(live_illumination_currents(page)["QPOL X"], plan["current_A"]["qpolx"])
                mode, options = live_illumination_options(page, {"C2": -1.11, "HPC X": .0123, "ADL": -9.123})
                args = parse_args(["trial", *options])
                self.assertEqual((mode, args.mg_feg, args.count, args.seed), (normal.MODE, mg, 1024, 2026))
                base = normal.mg_relay(self.profile)["current_A"] if mg else normal.dual_gap_drives(self.profile)
                actual = set_lenses(base, dict(args.current)) | dict(args.probe_current)
                expected = set_lenses(snapshot["current_A"], {"C2": -1.11, "ADL": -9.123})
                self.assertEqual(actual, expected | {"probe_hpc_hexapole_x": .0123})
                self.assertEqual(plan, snapshot)
                dialog = FEMIlluminationDialog(mode, self.profile, self.manifest)
                self.addCleanup(dialog.close)
                dialog.select_normal_trial(plan)
                with patch.object(QDialog, "exec", return_value=1):
                    dialog._edit_probe()
                reopened = parse_args(["trial", *dialog.arguments()])
                self.assertEqual(set_lenses(base, dict(reopened.current)) | dict(reopened.probe_current),
                                 plan["current_A"])

    def test_microprobe_keeps_manual_drives_without_importing_probe_corrector(self):
        for manual in (False, True):
            with self.subTest(manual=manual):
                page = self._fixture(micro=True, manual=manual)
                self.assertEqual(set(live_illumination_currents(page)), set(normal.B_ILLUMINATION_LENSES))
                mode, options = live_illumination_options(page, {"Mini": 120.5})
                args = parse_args(["trial", *options])
                self.assertEqual((mode, args.tem_b, args.count, args.seed), ("micro_probe", True, 1024, 2026))
                plan = page.result["illumination"]
                self.assertEqual(dict(args.current), plan.get("condenser_overrides_A", {}) | {"Mini": 120.5})
                self.assertFalse(args.probe_current or args.mg_feg or args.focus_lens)
                for key in ("TL12", "HP1", "P1"):
                    with self.assertRaises(ValueError):
                        live_illumination_options(page, {key: 0.})
                if manual:
                    _, reset = live_illumination_options(page, {"C1": plan["condenser_base_A"]["C1"]})
                    self.assertEqual(reset, tem_b_options(1024, 2026))

    def test_live_objective_updates_both_series_packs_and_retains_every_other_drive(self):
        for micro, mg in ((True, False), (False, False), (False, True)):
            with self.subTest(micro=micro, regulated=mg):
                page = self._fixture(micro=micro, mg=mg, manual=True)
                plan = page.result["illumination"]
                old = plan["current_A"]
                change = plan["lenses_A"]["OL"] * 1.0001
                mode, options = live_illumination_options(page, {"OL": change})
                args = parse_args(["trial", *options])
                self.assertEqual(dict(args.current)["OL"], change)
                self.assertEqual((args.tem_b, args.mg_feg), (micro, mg))
                new = set_lenses(old, dict(args.current)) | dict(args.probe_current)
                keys = packs(old, "OL")
                self.assertEqual(len(keys), 2)
                self.assertEqual(new, old | dict.fromkeys(keys, change))
                if micro:
                    plan["condenser_overrides_A"] = dict(args.current)
                plan.update(current_A=new, lenses_A=read_lenses(new))
                page._trial_options = mode, options
                page._illumination_settings[self.manifest, mode] = plan, tuple(options)
                self.assertEqual(live_illumination_currents(page)["OL"], change)
                _, next_opts = live_illumination_options(page, {"C2": -1.111})
                self.assertEqual(dict(parse_args(["trial", *next_opts]).current)["OL"], change)
                dialog = FEMIlluminationDialog(mode, self.profile, self.manifest)
                self.addCleanup(dialog.close)
                dialog.select_normal_trial(plan)
                self.assertTrue(dialog.ol_override.isChecked())
                self.assertEqual(dict(parse_args(["trial", *dialog.arguments()]).current)["OL"], change)
                if micro:
                    self.assertTrue(normal.matches_adjusted_tem_b(page.result, self.profile))
                    self.assertFalse(normal.matches_tem_b(page.result, self.profile))
                    plan["condenser_base_A"]["OL"] = change
                    self.assertFalse(normal.matches_adjusted_tem_b(page.result, self.profile))
                new[keys[0]] += .01
                self.assertFalse(live_illumination_currents(page))

    def test_reject_invalid_edits_stale_fields_and_inactive_references(self):
        page = self._fixture()
        for edit in (None, {}, {"C1": True}, {"Mini": float("nan")}, {"C1": 9., "OL": 0.},
                     {"HP1": float("inf")}, {"C2": "3"}, {"HP2": 1.1e6}):
            with self.subTest(edit=edit), self.assertRaises(ValueError):
                live_illumination_options(page, edit)
        for key, value in (("field_sha256", "stale"), ("geometry", "installed"),
                           ("mesh_lock", {}), ("foil_diameter_um", 42.)):
            with self.subTest(key=key), patch.dict(page.result["illumination"], {key: value}):
                self.assertFalse(live_illumination_currents(page))
                with self.assertRaises(ValueError):
                    live_illumination_options(page, {"C1": 1.})
        page._outdated_profiles.add(self.manifest)
        self.assertFalse(live_illumination_currents(page))
