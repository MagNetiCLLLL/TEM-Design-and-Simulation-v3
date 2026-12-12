"""Validate the removable condenser against the actual installed column and field inputs."""

from copy import deepcopy
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from temsim.cad.condenser_cartridge import UNRESOLVED
from temsim.cad.condenser_design import CartridgeDesign, build_condenser
from temsim.cad.mesh import meshes_from_solids
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.paths import bundled_root
from tools.nanoprobe_total_field.condenser_mechanics import generate, inputs


class CondenserTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.profile = load_profile(default_fem_profile())
        cls.column, cls.model = inputs(cls.profile)

    def test_retained_hardware_and_axial_stations(self):
        column, model = deepcopy(self.column), deepcopy(self.model)
        cases, margins = build_condenser(column, model)
        self.assertEqual((column, model), (self.column, self.model))
        baseline = {p.key: p for p in cases["installed"]}
        trial = {p.key: p for p in cases["split"]}
        self.assertEqual((len(baseline), len(trial)), (14, 23))
        for key in ("liner", "winding1", "winding2", "housing1", "housing2", "yoke1", "yoke2"):
            self.assertEqual(trial[key], baseline[key])
        for i, (start, stop) in enumerate(((40, 60), (190, 210)), 1):
            upstream = trial[f"core{i}"].shape["section_zr_mm"]
            downstream = trial[f"core{i+1}"].shape["section_zr_mm"]
            spacer = trial[f"spacer{i}"].shape["section_zr_mm"]
            self.assertEqual(max(z for z, r in upstream), start)
            self.assertEqual(min(z for z, r in downstream), stop)
            self.assertEqual([z for z, r in spacer if r == 30], [start, stop])
            self.assertEqual([z for z, r in spacer if r == 45.375], [start-1.35, stop+1.35])
        for name, target in dict(installed_tube_radial_nominal=0, tube_radial_nominal=.40,
                                 tube_radial_remaining=.17, former_radial_nominal=.625,
                                 end_plate_web=4.5, clearance_to_aperture=5, winding_seat_span=291.5,
                                 pilot_play_min=.01, lip_axial_relief_min=.11,
                                 outlet_radial_remaining=.11, outlet_land_remaining=2.885).items():
            self.assertAlmostEqual(margins[name], target, msg=name)
        for solids in cases.values():
            self.assertEqual(len(meshes_from_solids(solids, 32)), len(solids))

    def test_rejects_binds_and_missing_seats(self):
        for params in (dict(pole_bore_diameter=19.6), dict(pilot_radial_play=.009),
                       dict(stop_radial_relief=.02), dict(lip_length=1.48), dict(pilot_depth=-1.),
                       dict(back_relief_radius=31.), dict(shank_land=22.), dict(trim_shim=1.),
                       dict(middle_waist_radius=31.), dict(middle_land=42.),
                       dict(flange_width=12.), dict(entry_insulator=4.), dict(pilot_radius=float("nan"))):
            with self.subTest(params=params), self.assertRaises(ValueError):
                build_condenser(self.column, self.model, replace(CartridgeDesign(), **params))

    def test_rejects_incompatible_instrument(self):
        for key, field, value in (("condenser_aperture_2", "local_start_z_mm", 300),
                                  ("c1_c2_pole_piece_cartridge", "material_class", UNRESOLVED),
                                  ("condenser_lens_1_excitation_coil", "local_start_z_mm", 6)):
            column = deepcopy(self.column)
            next(p for p in column["parts"] if p["key"] == key)[field] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                build_condenser(column, self.model)

    def test_step_round_trip_and_control_volumes(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "candidate"
            report = generate(self.profile, dest, pitches=())
            self.assertTrue((dest / "C1-C2.png").read_bytes().startswith(b"\x89PNG"))
            self.assertIn("C1-C2.step", (dest / "C1-C2.html").read_text(encoding="utf-8"))
            step = report["step"]
            self.assertEqual(step["reimported_solid_count"], 23)
            self.assertEqual(step["interference_pairs_checked"], 253)
            self.assertGreater(step["occ_intersections"], 0)
            self.assertEqual(step["sha256"], sha256((dest / "C1-C2.step").read_bytes()).hexdigest())
            iron = sum(p["reimported_volume_mm3"] for p in step["parts"] if p["material"] == "soft_magnetic")
            self.assertAlmostEqual(iron / 1000, report["iron_volume_cm3"]["candidate"])
            self.assertLess(iron / 1000, report["iron_volume_cm3"]["installed"])
            self.assertLess(report["iron_volume_cm3"]["end_relief_only"],
                            report["iron_volume_cm3"]["solid_back"])
            self.assertAlmostEqual(report["narrow_bore_clearances_mm"]["tube_radial_remaining"], .02)
            with self.assertRaises(FileExistsError):
                generate(self.profile, dest, pitches=())
            self.assertEqual(self.profile, load_profile(default_fem_profile()))

    def test_published_study_and_menu_use_bundled_data(self):
        from temsim.gui.main_window import MainWindow

        root = bundled_root() / "docs/mechanical"
        data = json.loads((root / "C1-C2.json").read_text(encoding="utf-8"))
        self.assertEqual(data["step"]["sha256"], sha256((root / "C1-C2.step").read_bytes()).hexdigest())
        self.assertEqual([p["key"] for p in data["parts"]], [p["key"] for p in data["step"]["parts"]])
        for mesh in data["magnetic_check"]["meshes"]:
            installed, candidate = (mesh["results"][k] for k in ("installed", "candidate"))
            a, b = candidate["native_peak_mm_from_tip"]
            self.assertAlmostEqual(b-a, 150., delta=.5)
            self.assertLess(candidate["transfer"][0]["condition_number"],
                            installed["transfer"][0]["condition_number"])
        with TemporaryDirectory() as tmp, patch.dict("os.environ", {"TEMSIM_V3_ROOT": tmp}), \
                patch("PySide6.QtGui.QDesktopServices.openUrl", return_value=True) as launch:
            MainWindow._show_condenser_study(None)
            launch.assert_called_once()
            self.assertEqual(Path(launch.call_args.args[0].toLocalFile()), root / "C1-C2.html")
