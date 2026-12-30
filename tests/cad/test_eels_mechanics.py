"""The nominal FEM bodies and visible hardware must describe the same spectrometer."""

from copy import deepcopy
import unittest

import numpy as np

from temsim.assembly.part_model_3d import unplaced_part_meshes
from temsim.cad.catalog import part_solids
from temsim.cad.recording_checks import check_recording
from temsim.energy_filter_model_3d import energy_filter_frame_mm
from temsim.fem.eels_magnets import sections
from temsim.module_manifest import read_document
from temsim.part_materials import configured_region_colour
from temsim.paths import INSTRUMENT_CONFIG_ROOT


PRISM = "energy_filter_tapered_prism"
SLIT = "energy_filter_slit"


def vertices(xy):
    return np.unique(np.round(xy, 6), axis=0)


class EelsMechanics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        doc = read_document(INSTRUMENT_CONFIG_ROOT / "project_and_recording_system/EnergyFilter.toml")
        cls.parts = {p["key"]: p for p in doc["parts"]}
        cls.geometry = doc["geometry"]

    def local(self, key, runtime=None):
        part = self.parts[key]
        origin, basis = energy_filter_frame_mm(part, self.parts)
        meshes, _ = unplaced_part_meshes(part, self.parts, 32, runtime=runtime)
        for mesh in meshes:
            configured_region_colour(part, mesh.region, mesh.color)
            self.assertTrue(np.isfinite(mesh.vertices).all())
        return {mesh.region: (mesh.vertices - origin) @ basis for mesh in meshes if not mesh.wireframe}

    def test_prism_returns_taper_and_radial_guides(self):
        part = self.parts[PRISM]
        radius = part["prism_radius_mm"]
        meshes, _ = unplaced_part_meshes(part, self.parts, 64)
        self.assertEqual(sum(not m.wireframe for m in meshes), 12)
        outlines = {s.key: s.xy_mm for s in sections("prism")}
        for mesh in meshes:
            configured_region_colour(part, mesh.region, mesh.color)
            x, y, z = mesh.vertices.T
            radial = np.hypot(x - part["path_entrance_mm"], z + radius) - radius
            if mesh.region in outlines:
                np.testing.assert_allclose(
                    vertices(np.stack((radial, y), axis=1)), vertices(outlines[mesh.region]), atol=2.0e-6
                )
            elif mesh.wireframe:
                gap = part["pole_gap_mm"] * (1 + part["prism_radial_field_index"] * radial / radius)
                np.testing.assert_allclose(2 * np.abs(y), gap, atol=1.0e-6)

    def test_all_ten_carriers_match_fem_poles_and_coil_legs(self):
        outlines = {s.key: s.xy_mm for s in sections("quad")}
        for n in range(1, 11):
            key = f"energy_filter_multipole_{n:02d}"
            local = self.local(key)
            self.assertEqual(len(local), 25)
            for i in range(1, 13):
                pole = f"pole_{i:02d}"
                np.testing.assert_allclose(
                    vertices(local[pole][:, :2]), vertices(outlines[pole]), atol=2.0e-6
                )
                coil = f"coil_{i:02d}"
                legs = np.vstack([outlines[coil + side] for side in ("_plus", "_minus")])
                np.testing.assert_allclose(vertices(local[coil][:, :2]), vertices(legs), atol=2.0e-6)
                self.assertGreater(np.ptp(local[coil][:, 2]), np.ptp(local[pole][:, 2]))
                self.assertLessEqual(np.ptp(local[coil][:, 2]), self.parts[key]["housing_length_mm"] + 1.0e-6)

    def test_slit_follows_actual_gap_and_center(self):
        mm = self.local(SLIT, dict(gap_m=4.0e-6, centre_m=-13.0e-6))
        self.assertEqual(len(mm), 6)
        self.assertAlmostEqual(mm["blade_negative"][:, 0].max(), -0.015)
        self.assertAlmostEqual(mm["blade_positive"][:, 0].min(), -0.011)
        self.assertAlmostEqual(np.ptp(mm["blade_negative"][:, 2]), self.parts[SLIT]["blade_thickness_mm"])
        with self.assertRaises(ValueError):
            self.local(SLIT, dict(gap_m=1.0))

    def test_finite_electrodes_and_indirect_stack_preserve_the_active_datum(self):
        for name in ("shutter", "camera_deflector"):
            key = "energy_filter_" + name
            mm = self.local(key)
            self.assertEqual(len(mm), 5)
            gap = mm["electrode_positive"][:, 1].min() - mm["electrode_negative"][:, 1].max()
            self.assertAlmostEqual(gap, self.parts[key]["electrode_gap_mm"])
        self.assertEqual(len(self.local("energy_filter_dynamic_focus_electrostatic_quadrupole")), 9)
        self.assertEqual(len(self.local("energy_filter_bias_tube")), 4)
        mm = self.local("energy_filter_zebra")
        self.assertEqual(len(mm), 9)
        for n in range(1, 6):
            self.assertAlmostEqual(mm[f"active_strip_{n}_scintillator"][:, 2].min(), 0.0)
        for front, rear in (("optical_backing", "optical_sensor"), ("optical_sensor", "sensor_support")):
            self.assertAlmostEqual(mm[front][:, 2].max(), mm[rear][:, 2].min())

    def test_end_clearances_and_legacy_drawing(self):
        report = check_recording("EnergyFilter", self.parts, self.geometry)
        checks = {row["check"]: row["value_mm"] for row in report if "value_mm" in row}
        self.assertAlmostEqual(checks["prism_entrance_winding_clearance"], 7.0)
        self.assertAlmostEqual(checks["prism_exit_winding_clearance"], 4.0)
        self.assertAlmostEqual(checks["zebra_sensor_clearance"], 3.59)
        changed = deepcopy(self.parts)
        changed[PRISM]["prism_winding_overhang_mm"] = 20.0
        with self.assertRaisesRegex(ValueError, "overlap"):
            part_solids(changed[PRISM], changed)
        del changed[PRISM]["spectrometer_magnet_geometry"]
        self.assertEqual(len(part_solids(changed[PRISM], changed)), 2)
        self.assertEqual(len(part_solids(changed["energy_filter_multipole_01"], changed)), 1)
