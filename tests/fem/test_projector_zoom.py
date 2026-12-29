"""Isolation of named camera settings and signed laboratory-frame checks."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import projector, projector_zoom as zoom
from temsim.fem.profiles import load_profile
from temsim.paths import project_root


class ProjectorZoomTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = load_profile(project_root() / "configs/physics/normal_projector_cartridge.json")
        cls.ref = cls.config["branches"][0]

    @patch("temsim.fem.normal_default.matches_relay", return_value=True)
    def test_all_presets_retain_the_installed_objective_and_camera(self, _):
        report = {"illumination": {"geometry": "split_return"}}
        rows = []
        for target, band in zoom.TARGETS.items():
            config, entry = projector._normal_settings(
                {}, report, "imaging", "camera", target, self.config["objective_A"], self.config["voltage_V"])
            self.assertEqual(config["objective_A"], self.config["objective_A"])
            self.assertEqual(entry["zoom_band"], band)
            self.assertEqual(entry["target"], target)
            self.assertEqual(set(entry["drives_A"]), set(zoom.PROJECTORS))
            for key in ("detector", "hp2_rad", "dp_rad", "trim_rad", "reference_energy_eV"):
                self.assertEqual(entry[key], self.ref[key])
            self.assertEqual(entry["cartridge_A"] != self.ref["cartridge_A"], band == "LM")
            self.assertTrue(entry["camera_adapter"])
            for key in zoom.MULTIPOLES:
                self.assertEqual(entry["insert_A"][key] != 0., entry["multipoles_enabled"])
            rows.append(tuple(entry["drives_A"].values()))
        self.assertEqual(len(set(rows)), 10)
        mh = zoom.setting(self.ref, 100000)
        for key in ("cartridge_A", "drives_A", "insert_A"):
            self.assertEqual(mh[key], self.ref[key])
        with self.assertRaises(ValueError):
            zoom.setting(self.ref, 100.5)

    def test_sa_currents_are_distinct_and_stale_multipoles_rejected(self):
        rows = [zoom.setting(self.ref, target) for target in (*zoom.BANDS["SA"], 100000)]
        self.assertEqual(len({tuple(e["insert_A"][k] for k in zoom.MULTIPOLES) for e in rows}), 4)
        self.assertEqual(rows[-1]["insert_A"], self.ref["insert_A"])
        angle = np.radians(zoom.ANGLE_DEG)
        for row in rows[:-1]:
            m = row["target"]
            x, y = m*np.cos(angle), m*np.sin(angle)
            result = dict(status="PASS", xy_blocks=[[x, y], [-y, x], [0., 0.], [0., 0.]])
            cal = dict(mode="imaging", detector="camera", target=m, currents_a=row["drives_A"],
                       image_corrector=dict(currents_a=row["insert_A"].copy()))
            self.assertTrue(zoom.readout(cal, result)["multipoles_enabled"])
            cal["image_corrector"]["currents_a"]["HP2"] += .01
            with self.assertRaisesRegex(ValueError, "relay"):
                zoom.readout(cal, result)

    def test_small_angle_lens_fit_cannot_replace_the_nanoprobe_fit(self):
        for m in (10000, 20000, 50000, 100000):
            tem = zoom.setting(self.ref, m, illumination_mode="micro_probe")
            nano = zoom.setting(self.ref, m)
            self.assertTrue(tem["wide_exit"])
            self.assertFalse(nano["wide_exit"])
            self.assertEqual(tem["cartridge_A"], nano["cartridge_A"])
            self.assertFalse(tem["multipoles_enabled"])
            self.assertTrue(nano["multipoles_enabled"])
            self.assertNotEqual(tem["drives_A"], nano["drives_A"])
            angle = np.deg2rad(zoom.ANGLE_DEG)
            x, y = m*np.cos(angle), m*np.sin(angle)
            pencil = dict(status="PASS", xy_blocks=[[x, y], [-y, x], [0., 0.], [0., 0.]])
            cal = dict(mode="imaging", detector="camera", target=m, currents_a=tem["drives_A"],
                       image_corrector=dict(currents_a=tem["insert_A"]))
            self.assertFalse(zoom.readout(cal, pencil, illumination_mode="micro_probe")["multipoles_enabled"])
            with self.assertRaisesRegex(ValueError, "relay"):
                zoom.readout(cal, pencil, illumination_mode="nano_probe")
        with self.assertRaises(ValueError):
            zoom.setting(self.ref, 10000, illumination_mode="other")

    def test_measurement_checks_direction_scale_and_relay(self):
        entry = zoom.setting(self.ref, 100)
        cal = dict(mode="imaging", detector="camera", target=100, currents_a=entry["drives_A"],
                   image_corrector=dict(currents_a=entry["insert_A"], cartridge_A=entry["cartridge_A"]))
        def pencil(m, angle):
            a = np.deg2rad(angle)
            x, y = m*np.cos(a), m*np.sin(a)
            return dict(status="PASS", xy_blocks=[[x, y], [-y, x], [0., 0.], [0., 0.]])
        good = pencil(100, zoom.ANGLE_DEG)
        measured = zoom.readout(cal, good)
        self.assertEqual(measured["band"], "LM")
        self.assertAlmostEqual(measured["angle_error_deg"], 0.)
        for bad in (pencil(100, zoom.ANGLE_DEG+180), pencil(100, zoom.ANGLE_DEG+.02),
                    pencil(101, zoom.ANGLE_DEG), dict(good, status="FAIL")):
            with self.assertRaises(ValueError):
                zoom.readout(cal, bad)
        for group, key in (("currents_a", "HP1"), ("currents_a", "TL11"), ("cartridge_A", "I01")):
            bad = deepcopy(cal)
            bad["image_corrector"][group][key] += 1
            with self.assertRaises(ValueError):
                zoom.readout(bad, good)
        cal["currents_a"]["P1"] += 1
        with self.assertRaises(ValueError):
            zoom.readout(cal, good)
        self.assertEqual(zoom.readout(dict(cal, currents_a=zoom.setting(self.ref, 100)["drives_A"]), good),
                         measured)
