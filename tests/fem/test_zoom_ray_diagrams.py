"""B illumination selection and field-survey provenance in full-column exports."""
import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from temsim.fem import normal_default
from temsim.gui.illumination_controls import tem_b_options
from tools.nanoprobe_total_field.whole_ray_diagram import _launch
from tools.nanoprobe_total_field import zoom_ray_diagrams as diagrams


def _receipt(mode):
    nano = mode == normal_default.MODE
    alpha = 29.56 if nano else .45
    tilt = 30. if nano else alpha
    cone = dict(hits=64, rays=64, max_offset_nm=1.5, cone_mrad=tilt)
    field = dict(illumination_mode=mode, survey_cone_mrad=tilt, survey_cone=cone, clear_diameter_um=1.2,
                 rotation_deg=-105., angle_error_deg=0., target=100000, magnification=100000,
                 min_magnification=100000, effective_diameter_um=1.3, transmitted_diameter_um=1.4,
                 max_radial_error=.001, max_angle_error_deg=.03, chief_rays=32, rings=[dict(stops={})])
    if nano:
        field.update(normal_cone=cone, clear_30mrad_diameter_um=1.2, rim_cone=dict(hits=64, rays=64))
    currents = {k: i-9.5 for i, k in enumerate((*diagrams.ROUND, *diagrams.MULTIPOLES))}
    zoom = dict(band="Mh", rotation_deg=-105., multipoles_enabled=True)
    images = [dict(a=10**i, z_mm=2000.+i) for i in range(1, 5)]
    sa = dict(aperture_z_mm=2001., image_z_mm=2001., error_mm=0., magnification=10., tolerance_mm=.001,
              status="PASS", pencil_error_mm=0., pencil_magnification=10., pencil_b_norm_mm=0.)
    cal = dict(zoom=zoom, target=100000, detector_z_mm=3586.65, sample_z_mm=1599.2, a=100000, sa_plane=sa,
               currents_a=dict.fromkeys(("OL", *diagrams.PROJECTORS), 1.),
               image_corrector=dict(currents_a=currents), intermediate_planes=dict(images=images))
    return dict(calibration=cal, validation={}, illumination_mode=mode, illumination_alpha95_mrad=alpha,
                zoom_survey=field, incident_landings_sha256="beam",
                geometry=dict(stops=[], planes_mm=dict(selected_area_aperture=2001.)),
                camera_adapter=dict(inner_radius_mm=14.), post_crossovers=dict(count=4),
                specimen_rays=42, detector_rays=42, blocked=0, turned=0, missed=0, detector_pA=12.)


class ZoomRayDiagramTests(unittest.TestCase):
    def test_actual_camera_uses_unsorted_ids_and_excludes_intercepts_from_rms(self):
        report = dict(landings_sha256="beam", field_sha256="b", sample=4, sample_nA=.010,
                      emitted=100, gun_exit=15, C2_transmitted=4)
        sample = np.zeros((4, 4))
        sample[2, 0] = 1.e-6
        rays = dict(ray_ids=np.array([5, 3, 7, 1]), current_uA=np.array([1., 2., 3., 4.])*1.e-6,
                    end=sample)
        result = _receipt("micro_probe")
        result["zoom_survey"].update(target=1000., target_rotation_deg=90.)
        result["geometry"].update(detector="camera", outer_mm=2.,
                                  stops=[dict(key="grounded_liner", start_mm=1.)])
        result.update(incident_sha256="b", detector_rays=1, detector_pA=3., blocked=1, blocked_pA=1.,
                      missed=1, missed_pA=4., turned=1, turned_pA=2.)
        perm = [2, 3, 0, 1]
        paths = dict(all_ids=rays["ray_ids"][perm], current_uA=rays["current_uA"][perm],
                     final_mm=np.array([[0., 1.002], [3., 1.], [np.nan]*2, [np.nan]*2]),
                     all_hit=np.array([True, False, False, False]),
                     all_stop_index=np.array([-1, -1, 0, diagrams.TURNED]))
        row = diagrams.arrival_record(report, rays, result, paths)
        self.assertAlmostEqual(row["hit_weighted_rms_nm"], 2.)
        self.assertEqual(row["detector_pA"], 3.)
        self.assertIn("liner", row["stops"])
        self.assertEqual((row["liner"], row["liner_pA"], row["dpa_pA"]), (1, 1., 0.))
        self.assertEqual((row["inside_clear"], row["inside_clear_hits"], row["inside_clear_blocked"]), (3, 0, 1))
        result["geometry"]["stops"][0]["key"] = diagrams.DPA
        row = diagrams.arrival_record(report, rays, result, paths)
        self.assertEqual((row["liner"], row["dpa"], row["dpa_pA"]), (0, 1, 1.))
        paths["current_uA"] = paths["current_uA"][::-1]
        with self.assertRaisesRegex(ValueError, "identities"):
            diagrams.arrival_record(report, rays, result, paths)

    def test_reconstruct_gui_launch_with_requested_seed_and_count(self):
        plan = dict(mode="micro_probe", geometry="split", tem_b=True, count=640, seed=9876)
        self.assertEqual(_launch(plan), ("micro_probe", tem_b_options(640, 9876)))
        with self.assertRaises(ValueError):
            _launch(dict(plan, tem_b=False))
        with self.assertRaises(ValueError):
            _launch(dict(plan, mode=normal_default.MODE))
        nano = dict(plan, mode=normal_default.MODE, geometry=normal_default.DUAL_GAP, tem_b=False)
        self.assertEqual(_launch(nano), (normal_default.MODE, normal_default.dual_gap_options(640, 9876)))

    def test_series_uses_the_measured_cone_and_five_signed_multipole_currents(self):
        with (TemporaryDirectory() as folder, patch.object(diagrams, "validate_adapter"),
              patch.object(diagrams, "validate_mount"),
              patch.object(diagrams, "readout", side_effect=lambda cal, _, **kwargs: cal["zoom"])):
            root = Path(folder)
            for mode in ("micro_probe", normal_default.MODE):
                record = _receipt(mode)
                diagrams.export_series(root, [record])
                with (root / "series.csv").open(encoding="utf-8") as stream:
                    row, = csv.DictReader(stream)
                with (root / "rings.csv").open(encoding="utf-8") as stream:
                    ring, = csv.DictReader(stream)
                for data in (row, ring):
                    self.assertEqual(data["illumination_mode"], mode)
                    self.assertEqual(float(data["survey_cone_mrad"]), .45 if mode == "micro_probe" else 30.)
                self.assertEqual(row["clear_30mrad_diameter_um"], "" if mode == "micro_probe" else "1.2")
                self.assertEqual(row["survey_cone_hits"], "64")
                self.assertEqual(float(row["sa_image_z_mm"]), float(row["sa_plane_z_mm"]))
                currents = record["calibration"]["image_corrector"]["currents_a"]
                for key in ("HX1", "HX2", "HP1", "HP2", "DP"):
                    self.assertEqual(float(row[key+"_A"]), currents[key])
            with self.assertRaises(ValueError):
                diagrams.export_series(root, [_receipt("micro_probe"), _receipt(normal_default.MODE)])
            bad = _receipt("micro_probe")
            bad["zoom_survey"]["survey_cone_mrad"] = 30.
            with self.assertRaises(ValueError):
                diagrams.export_series(root, [bad])
            bad = _receipt("micro_probe")
            bad["geometry"]["planes_mm"]["selected_area_aperture"] += .01
            with self.assertRaises(ValueError):
                diagrams.export_series(root, [bad])

    def test_tem_cli_fresh_launch_dispatch(self):
        with (TemporaryDirectory() as folder, patch.object(diagrams, "limit_worker"),
              patch.object(diagrams, "run_micro_b", side_effect=InterruptedError) as launch,
              patch.object(diagrams, "run_dual_gap") as normal):
            output = Path(folder) / "run"
            with self.assertRaises(InterruptedError):
                diagrams.main([str(output), "--tem-b", "--count", "1600", "--targets", "100",
                               "--sa-aperture-um", "200"])
            launch.assert_called_once_with(output.resolve() / "illumination", diagrams.default_fem_profile(),
                                           count=1600)
            normal.assert_not_called()
