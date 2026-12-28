"""Geometric, vacuum-wave and detector evidence remain separate."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem.profiles import default_fem_profile, load_profile
from tests.fem.test_normal_default import make_trace
from tools.nanoprobe_total_field import normal_default_check as checks
from tools.nanoprobe_total_field.normal_default_check import _check_origin, _line, _peaks_2d, measure


class NormalCheckTests(unittest.TestCase):
    def test_vertical_displacement_is_visible_even_if_the_line_passes(self):
        x = np.arange(-8, 9)*.017
        image = np.ones((17, 17), int)
        image[8, [4, 12]] = 95
        image[9, [4, 12]] = 102
        self.assertTrue(_line(x, image)["nominal_columns_both_local_maxima"])
        for peak in _peaks_2d(x, image):
            self.assertFalse(peak["nominal_above_eight_neighbors"])
            np.testing.assert_allclose(peak["offset_xy_pm"], [0., 17.])

    def test_inconsistent_scan_displacements_fail_the_audit(self):
        valid = dict(method="vacuum-peak-v1", pitch_nm=.004, peak_before_xy_nm=[.01, -.01],
                     applied_shift_xy_nm=[-.01, .01], peak_after_xy_nm=[0., 0.])
        _check_origin(valid)
        for change in (dict(applied_shift_xy_nm=[.01, -.01]), dict(peak_after_xy_nm=[0., .004]),
                       dict(pitch_nm=0.), dict(peak_before_xy_nm=[np.nan, 0.])):
            with self.assertRaises(ValueError):
                _check_origin(valid | change)

    def test_shifted_sampled_peaks_do_not_replace_the_nominal_test(self):
        image = np.ones((17, 17), int)
        image[8, [4, 5, 8, 12, 13]] = [50, 100, 10, 40, 90]
        line = _line(np.arange(-8, 9)*.017, image)
        self.assertFalse(line["nominal_columns_both_local_maxima"])
        self.assertEqual(line["peak_is_local_maximum"], [True, True])
        self.assertAlmostEqual(line["peak_spacing_pm"], 136.)
        np.testing.assert_allclose(line["peak_offset_pm"], [17., 17.])
        self.assertAlmostEqual(line["midpoint_dip_relative_to_weaker_column"], .75)
        self.assertAlmostEqual(line["midpoint_dip_relative_to_weaker_sampled_peak"], 1.-10/90)

    def test_new_wave_and_scan_must_match_the_measured_arrivals(self):
        folder = Path(self.enterContext(TemporaryDirectory()))
        directory = folder / "illumination"
        source = make_trace(directory, load_profile(default_fem_profile()))
        for bins in (16, 128):
            output = folder / f"wave{bins}"
            output.mkdir()
            data = output / "wave.npz"
            np.savez(data, intensity_uA=[source["sample_nA"] / 1000])
            wave = dict(source["geometric_probe"], modes=bins, rays=source["sample"],
                        min_effective_rays_per_channel=1, groups_under_100_effective_rays=bins, warnings=[])
            row = dict(field_sha256=source["field_sha256"], landings_sha256=source["landings_sha256"],
                       wave_sha256=hashlib.sha256(data.read_bytes()).hexdigest(), wave=wave)
            (output / "report.json").write_text(json.dumps(row), encoding="utf-8")
        scan = folder / "haadf"
        scan.mkdir()
        (scan / "landings.npz").write_bytes((directory / "landings.npz").read_bytes())
        x = np.arange(-8, 9) * .017
        counts = np.ones((17, 17), int)
        counts[8, [4, 12]] = 100
        origin = dict(method="vacuum-peak-v1", pitch_nm=.004, peak_before_xy_nm=[.01, -.01],
                      applied_shift_xy_nm=[-.01, .01], peak_after_xy_nm=[0., 0.])
        meta = dict(source, arrivals=source["sample"], sample_pA=source["sample_nA"]*1000,
                    scan_registration=origin, wave=dict(wave, peak_xy_nm=[0., 0.]),
                    dwell_us=1000, shot_seed=4721, detector_mrad=[50., 200.])
        with (patch.object(checks, "audit_channels", return_value={"status": "PASS"}),
              patch.object(checks, "load_scan", return_value=(x, x, {"detected": counts}, meta))):
            result = measure(directory, folder)
            self.assertEqual(result["haadf"]["line"]["peak_indices"], [4, 12])
            self.assertEqual([p["index_xy"] for p in result["haadf"]["peaks_2d"]], [[4, 8], [12, 8]])
            self.assertEqual(set(result["waves"]), {"16", "128"})
            self.assertEqual(result["geometric_screen"], source["geometric_screen"])
            batches = result["geometry"]["batches"]
            self.assertEqual(sum(r["arrivals"] for r in batches), source["sample"])
            self.assertAlmostEqual(sum(r["contribution_pA"] for r in batches), source["sample_nA"]*1e3)
            meta["sample_pA"] *= .9
            with self.assertRaisesRegex(ValueError, "different source records"):
                measure(directory, folder)
