"""Recording checks use the same resolved projector and filter definitions as the column."""
from copy import deepcopy
from math import sqrt
import tomllib
import unittest

from temsim.cad.recording_checks import check_recording
from temsim.paths import INSTRUMENT_CONFIG_ROOT
from temsim.subassemblies import resolve_document


def resolved(variant):
    file = INSTRUMENT_CONFIG_ROOT / "project_and_recording_system" / f"{variant}.toml"
    with file.open("rb") as stream:
        doc = resolve_document(tomllib.load(stream), file)
    return {p["key"]: p for p in doc["parts"]}, doc["geometry"]


def result(items, key, check):
    matches = [row for row in items if row["key"] == key and row["check"] == check]
    if len(matches) != 1:
        raise AssertionError((key, check, matches))
    return matches[0]


class RecordingChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.inputs = {name: resolved(name) for name in ("NoEnergyFilter", "EnergyFilter")}

    def test_installed_variants_and_distinct_winding_packs_are_read_only(self):
        original = deepcopy(self.inputs)
        for variant, (rows, geometry) in self.inputs.items():
            with self.subTest(variant=variant):
                findings = check_recording(variant, rows, geometry)
                self.assertFalse([r for r in findings if r["status"] == "error"])
                expected = 648 if variant == "NoEnergyFilter" else 720
                pack = result(findings, "intermediate_lens_excitation_coil", "winding_pack")
                self.assertIn(f"{expected} turns", pack["detail"])
                for key in ("intermediate_lens", "projector_lens_2"):
                    margin = result(findings, key, "projector_liner_clearance")
                    self.assertEqual(margin["status"], "review")
                    self.assertAlmostEqual(margin["value_mm"], 0.)
                # DL and P1 are optical reference planes. Neither is an opposed tip pair.
                spacing = result(findings, "projector_lens_1", "projector_face_spacing")
                self.assertAlmostEqual(spacing["value_mm"], 40.)
                self.assertNotEqual(spacing["value_mm"], rows["projector_lens_1"]["pole_gap_mm"])
                self.assertEqual(result(findings, "flu_screen", "inserted_screen_normal")["status"], "pass")
        self.assertEqual(self.inputs, original)

    def test_square_camera_needs_its_diagonal_and_uses_actual_chamber_id(self):
        rows, geometry = deepcopy(self.inputs["NoEnergyFilter"])
        rows["camera_recording_housing"]["mechanical_inner_diameter_mm"] = 70.
        rows["flu_screen"]["rotation_x_mrad"] = 5.
        items = check_recording("NoEnergyFilter", rows, geometry)
        camera = result(items, "camera", "receiver_radial_clearance")
        self.assertEqual(camera["status"], "error")
        self.assertAlmostEqual(camera["value_mm"], 35 - 57.344/sqrt(2))
        self.assertAlmostEqual(result(items, "flu_screen", "receiver_radial_clearance")["value_mm"], 50.)
        self.assertEqual(result(items, "flu_screen", "inserted_screen_normal")["status"], "review")

    def test_dpa_slab_has_finite_width_and_can_obstruct_haadf(self):
        rows, geometry = deepcopy(self.inputs["NoEnergyFilter"])
        key = "projection_chamber_dpa_aperture"
        self.assertEqual(rows[key]["length_mm"], 0.)
        items = check_recording("NoEnergyFilter", rows, geometry)
        self.assertAlmostEqual(result(items, "haadf", "receiver_axial_clearance")["value_mm"], 7.15)
        rows[key]["plate_thickness_mm"] = 15.
        rows[key]["mechanical_bore_diameter_mm"] = 22.
        items = check_recording("NoEnergyFilter", rows, geometry)
        self.assertEqual(result(items, "haadf", "receiver_axial_clearance")["status"], "error")
        self.assertEqual(result(items, key, "dpa_plate_land")["status"], "error")

    def test_filter_path_uses_separate_straight_runs_and_finite_housings(self):
        rows, geometry = deepcopy(self.inputs["EnergyFilter"])
        items = check_recording("EnergyFilter", rows, geometry)
        self.assertAlmostEqual(result(items, "camera", "camera_enclosure")["value_mm"], 72.75)
        self.assertAlmostEqual(result(items, "energy_filter_multipole_04", "filter_path_spacing")["value_mm"], 18.)
        for key in ("energy_filter_multipole_08", "energy_filter_bias_tube"):
            self.assertEqual(result(items, key, "filter_path_spacing")["status"], "review")
        # A widened envelope collides even when every branch part still has zero z length.
        rows["energy_filter_multipole_08"]["housing_length_mm"] += 2.
        rows["energy_filter_zebra"]["strip_active_width_mm"] += 1.
        items = check_recording("EnergyFilter", rows, geometry)
        gap = result(items, "energy_filter_multipole_08", "filter_path_spacing")
        self.assertEqual((gap["value_mm"], gap["status"]), (-1., "error"))
        self.assertEqual(result(items, "energy_filter_zebra", "zebra_strip_active_width_mm")["status"], "error")
        self.assertAlmostEqual(result(items, "energy_filter_zebra", "zebra_rear_clearance")["value_mm"], 4.49)

    def test_projector_material_or_contour_edits_do_not_suppress_chamber_checks(self):
        rows, geometry = deepcopy(self.inputs["NoEnergyFilter"])
        rows["projector_lens_1_yoke"]["material_class"] = "insulator"
        rows["diffraction_lens_excitation_coil"]["winding_turn_count"] += 1
        items = check_recording("NoEnergyFilter", rows, geometry)
        self.assertEqual(result(items, "projector_lens_1_yoke", "projector_material")["status"], "review")
        self.assertEqual(result(items, "diffraction_lens_excitation_coil", "winding_pack")["status"], "error")
        geometry["vacuum_liner_wall_thickness_mm"] += .1
        items = check_recording("NoEnergyFilter", rows, geometry)
        self.assertEqual(result(items, "diffraction_lens", "projector_geometry")["status"], "error")
        self.assertEqual(result(items, "bf", "receiver_containment")["status"], "pass")

    def test_physical_material_and_readout_variants_are_reviewed_separately(self):
        rows, geometry = deepcopy(self.inputs["EnergyFilter"])
        rows["energy_filter_zebra"]["strip_count"] = 4
        rows["energy_filter_shutter"]["electrode_gap_mm"] = 31.
        rows["dl_il_return_yoke"]["material_class"] = "non_magnetic_structural"
        items = check_recording("EnergyFilter", rows, geometry)
        readout = result(items, "energy_filter_zebra", "zebra_readout_reference")
        self.assertEqual(readout["status"], "review")
        self.assertIn("ds0510", readout["source"])
        self.assertEqual(result(items, "energy_filter_shutter", "filter_electrode_envelope")["status"], "error")
        self.assertEqual(result(items, "dl_il_return_yoke", "projector_material")["status"], "review")
