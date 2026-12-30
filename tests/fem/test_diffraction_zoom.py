"""TEM Microprobe camera transfer, finite angular field and receiver accounting."""
from copy import deepcopy
import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import diffraction_zoom as dz, projector_zoom as iz
from temsim.fem.diffraction_survey import survey
from tools.nanoprobe_total_field.tem_switch import census, pairings, series


class DiffractionTests(unittest.TestCase):
    def test_minimum_over_all_signed_supplies_in_both_directions(self):
        rows, vectors = {}, {}
        for _, mode, detector, target in series():
            if detector != "camera":
                continue
            entry = (iz.setting(dz._reference(), target, illumination_mode="micro_probe")
                     if mode == "imaging" else dz.setting(dz._reference(), target))
            rows[mode, target] = {**entry["insert_A"], **entry["drives_A"], **entry["cartridge_A"]}
            vectors[mode, target] = dz.current_vector(mode, target)
        self.assertEqual(len(rows), 21)
        for (mode, target), source in rows.items():
            expected, best = min((math.sqrt(sum((source[k]-other[k])**2 for k in source)), value)
                                 for (alt, value), other in rows.items() if mode != alt)
            selected, actual = dz.nearest(mode, target)
            self.assertEqual(selected, best)
            self.assertAlmostEqual(actual, expected, places=10)
        self.assertEqual(len(pairings(vectors)), 21)
        vectors["imaging", 100] = vectors["diffraction", 5000]
        with self.assertRaisesRegex(ValueError, "optimum"):
            pairings(vectors)

    def test_presets_keep_winding_orientation_and_camera(self):
        ref = dz._reference()
        original = deepcopy(ref)
        for length in dz.LENGTHS:
            entry = dz.setting(ref, length)
            self.assertTrue(entry["wide_exit"] and entry["camera_adapter"])
            self.assertEqual(entry["cartridge_A"], ref["cartridge_A"])
            for key in ("hp2_rad", "dp_rad", "trim_rad"):
                self.assertEqual(entry[key], ref[key])
        self.assertEqual(ref, original)
        for length, detector in ((99, "camera"), (5000, "flu_screen"), (50, "haadf")):
            with self.assertRaises(ValueError):
                dz.setting(ref, length, detector)

    def test_reject_missing_length_or_invalid_excitation(self):
        for defect in ("missing", "nan", "extra"):
            data = deepcopy(dz._table())
            if defect == "missing":
                del data["camera"]["200"]
            elif defect == "nan":
                data["camera"]["50"]["P2"] = np.nan
            else:
                data["screen_50mm"]["OL"] = 0.
            with patch.object(dz, "load_profile", return_value=data), self.assertRaises(ValueError):
                dz._table.__wrapped__()

    def test_length_does_not_hide_wrong_parity_or_residual_image_term(self):
        entry = dz.setting(dz._reference(), 200)
        stage = dict(currents_a=entry["insert_A"], cartridge_A=entry["cartridge_A"],
                     rotation_rad=dict(HP1=0., HP2=entry["hp2_rad"], DP=entry["dp_rad"], **entry["trim_rad"]))
        cal = dict(mode="diffraction", target=200, detector="camera", image_corrector=stage,
                   currents_a=entry["drives_A"], validation=dict(tolerance=1.e-4))
        phi = np.radians(iz.ANGLE_DEG)
        u, v = 200*np.cos(phi), 200*np.sin(phi)
        block = np.array([[0., 0.], [0., 0.], [u, v], [-v, u]])
        validation = dict(status="PASS", xy_blocks=block)
        self.assertAlmostEqual(dz.readout(cal, validation)["camera_length_mm"], 200.)
        for change in ([-1., -1.], [1., -1.], [1.01, 1.]):
            with self.assertRaises(ValueError):
                dz.readout(cal, dict(validation, xy_blocks=block*change))
        block[0, 0] = .001
        with self.assertRaises(ValueError):
            dz.readout(cal, validation)

    @patch("temsim.fem.diffraction_survey.validate_diffraction")
    def test_clear_cone_smaller_than_ideal_chief_radius(self, validate):
        geometry = SimpleNamespace(outer_mm=28.672, summary=lambda: {})
        angle = iz.ANGLE_DEG
        length = 5000

        def trace(states, energy, *, keep, check_turns):
            z = (states[:, 2]+1j*states[:, 3])*length*np.exp(1j*np.deg2rad(angle))
            pos = np.column_stack((z.real, z.imag))
            return SimpleNamespace(final_mm=pos, hit=np.max(abs(pos), axis=1) <= geometry.outer_mm,
                                   stop_index=np.full(len(z), -1), stop_z_mm=np.zeros(len(z)))

        tracer = SimpleNamespace(geometry=geometry, radii=[1.], trace=trace)
        zoom = dict(target_rotation_deg=angle, rotation_deg=angle)
        data = dict(geometry={}, calibration=dict(energy_ev=3.e5, target=length, diffraction_zoom=zoom),
                    illumination_d95_nm=1000., illumination_alpha95_mrad=.4)
        report = survey(tracer, data)
        validate.assert_called_once_with(data)
        self.assertAlmostEqual(report["usable_mrad"], 5.734, delta=.002)
        self.assertAlmostEqual(report["clear_mrad"], 5.34, delta=.02)
        self.assertLess(report["max_radial_error"], 1.e-12)
        self.assertEqual(report["bundles"][0]["hits"], 20*9*9)

    def test_recount_after_ray_permutation_uses_square_chip_and_current(self):
        rays = dict(ray_ids=np.array([2, 1]), current_uA=np.array([1., 2.])*1.e-6)
        data = dict(geometry=dict(detector="camera", outer_mm=1., stops=[]), detector_rays=1,
                    detector_pA=2., missed=1, missed_pA=1., blocked=0, blocked_pA=0.,
                    turned=0, turned_pA=0.)
        arrays = dict(all_ids=np.array([1, 2]), current_uA=rays["current_uA"][::-1],
                      final_mm=np.array([[.9, .9], [1.1, 0.]]),
                      all_hit=np.array([True, False]), all_stop_index=np.array([-1, -1]))
        self.assertEqual(census(rays, data, arrays)["detector_pA"], 2.)
        with self.assertRaises(ValueError):
            census(rays, data, dict(arrays, all_ids=np.array([2, 1])))
        with self.assertRaises(ValueError):
            census(rays, data, dict(arrays, all_hit=np.array([True, True])))
