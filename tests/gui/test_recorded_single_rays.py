"""Recorded single-electron display must preserve lineage, scope and physical endpoints."""
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

from temsim.gui.recorded_single_rays import recorded_paths


def _branch(ids, z, x, keys, stops):
    return NS(source_ray_id=np.array(ids), source_azimuth_rad=np.zeros(len(ids)),
              z=np.array(z, float), x=np.asarray(x, float)*.001, y=np.zeros_like(x, float),
              alive=~np.isfinite(stops), blocked_key=keys, blocked_z=np.asarray(stops, float))


def _editor(method="thin"):
    # Deliberately change column order at both handoffs. History column 0
    # and incident column 1 both belong to source 71.
    ids = np.array([71, 8])
    history = NS(z_mm=np.array([[-.001, -.002], [0., 0.]]),
                 x_m=np.array([[.001, .002], [0., 0.]]), y_m=np.zeros((2, 2)))
    gun = NS(exit_bundle=NS(ray_id=ids, alive=np.ones(2, bool)), equal_time_history=history)
    front = _branch([8, 71], [0., 5., 10.], [[0., 0.], [4., 9.], [3., 2.]],
                    ["", ""], [np.nan, np.nan])
    back = _branch([71, 8], [10., 12., 16.], [[2., 3.], [3., -2.], [5., -1.]],
                   ["camera", "wall"], [14., 12.])
    state = NS(simulation_mode="ideal_thin" if method == "thin" else "unified",
               round_lens_field_model="copper_coil", sample=NS(z_mm=10., inserted=False),
               energy_filter=NS(enabled=False), electron_gun=NS(exit_plane_z_mm=5.),
               recording_planes=[NS(key="camera", inserted=True, z_mm=14.)], lenses=[], apertures=[])
    sim = NS(gun_trace=gun, incident=front, branches={"000": back})
    result = NS(model_signature="current", state_snapshot=state, simulation=sim, workflow="rays")
    return NS(_material_fields_active=False, state=state,
              workspace=NS(_last_result=result, _ray_extent_stale=False),
              _state_operating_mode_keys=lambda state: ("nano_probe", "imaging"))


def _fem():
    front = NS(z_mm=np.array([0., 5., 10.]), source_ids=np.array([8, 71, 52]),
               groups=np.array([3, 3, 1]), xy_mm=np.zeros((3, 3, 2)))
    post = NS(z_mm=np.array([10., 12., 14.]), source_ids=np.array([71, 8]),
              groups=np.array([4, 5]), xy_mm=np.zeros((2, 3, 2)))
    front.xy_mm[1, :, 0] = [0., 9., 2.]
    post.xy_mm[0, :, 0] = [2., 3., 4.]
    context = dict(method="hard_edge_lens_fem", mode="diffraction", illumination="micro_probe",
                   projection_sha256="path", field_sha256="field", receiver="flu_screen",
                   specimen=dict(specimen="vacuum"), profile="test")
    data = dict(incident_sha256="field", incident_landings_sha256="landings", path_sha256="path",
                calibration=dict(mode="diffraction"), illumination_mode="micro_probe",
                geometry=dict(sample_z_mm=10., detector_z_mm=14., detector="flu_screen"))
    result = dict(field_sha256="field", landings_sha256="landings", illumination=context["illumination"])
    return NS(_material_fields_active=True, _single_electron_context=lambda: context,
              fem_page=NS(result=result, ray_paths=front, projection=(data, post), _preview=None))


@patch("temsim.gui.recorded_single_rays.state_model_signature", lambda state: "current")
class EditorReplayTests(unittest.TestCase):
    def test_independent_gun_and_branch_order_and_intersection(self):
        for method in ("thin", "coil"):
            paths = recorded_paths(_editor(method))
            self.assertEqual(list(paths), [71])
            ray = paths[71]
            self.assertEqual(ray.metadata["method"], method)
            self.assertEqual(ray.metadata["component"], "camera")
            self.assertTrue(ray.metadata["preview_only"])
            self.assertEqual(ray.metadata["cache_kind"], "recorded")
            self.assertEqual(ray.launch, {})
            self.assertIn("no new count", ray.summary)
            np.testing.assert_allclose(ray.x_mm, [1., 0., 9., 2., 3., 4.])
            np.testing.assert_allclose(ray.z_mm, [-.001, 0., 5., 10., 12., 14.])

    def test_stale_missing_or_malformed_history_is_not_replayed(self):
        w = _editor()
        w.workspace._ray_extent_stale = True
        with self.assertRaises(ValueError):
            recorded_paths(w)
        w.workspace._ray_extent_stale = False
        w.workspace._last_result.model_signature = "previous"
        with self.assertRaises(ValueError):
            recorded_paths(w)
        w.workspace._last_result.model_signature = "current"
        sim = w.workspace._last_result.simulation
        sim.branches["000"].x[0, 0] = -.5
        with self.assertRaisesRegex(ValueError, "specimen"):
            recorded_paths(w)[71]
        sim.gun_trace = None
        with self.assertRaisesRegex(ValueError, "gun"):
            recorded_paths(w)

    def test_unknown_lineage_and_absent_receivers(self):
        w = _editor()
        w.workspace._last_result.simulation.incident.source_ray_id[:] = 8
        with self.assertRaisesRegex(ValueError, "source ID"):
            recorded_paths(w)
        w = _editor()
        w.state.recording_planes[0].inserted = False
        with self.assertRaisesRegex(ValueError, "inserted detector"):
            recorded_paths(w)
        w = _editor()
        w.state.sample = NS(inserted=True, thickness_nm=1., specimen_mode="atomic")
        with self.assertRaisesRegex(ValueError, "vacuum"):
            recorded_paths(w)


@patch("temsim.fem.profiles.load_profile", lambda _: {})
@patch("temsim.fem.single_receiver._markers", lambda *args: [["Tip", 0.], ["Screen", 14.]])
class FEMReplayTests(unittest.TestCase):
    def test_only_complete_recorded_hits(self):
        paths = recorded_paths(_fem())
        self.assertEqual(list(paths), [71])
        self.assertEqual(paths[71].metadata["illumination"], "micro_probe")
        self.assertEqual(paths[71].metadata["source_id"], 71)
        np.testing.assert_allclose(paths[71].x_mm, [0., 9., 2., 3., 4.])
        np.testing.assert_allclose(paths[71].z_mm, [0., 5., 10., 12., 14.])

    def test_incompatible_readout_material_scan_and_census(self):
        for changes in (dict(receiver="camera"), dict(specimen=dict(specimen="amorphous_carbon")),
                        dict(scan_nm=[0., 1.]), dict(mode="imaging"), dict(illumination="nano_probe"),
                        dict(field_sha256="other"), dict(projection_sha256="other")):
            with self.subTest(changes=changes):
                window = _fem()
                window._single_electron_context().update(changes)
                with self.assertRaises(ValueError):
                    recorded_paths(window)
        window = _fem()
        window.fem_page.result["landings_sha256"] = "other"
        with self.assertRaises(ValueError):
            recorded_paths(window)

    def test_preview_missing_and_disconnected_segments(self):
        window = _fem()
        window.fem_page._preview = object()
        with self.assertRaises(ValueError):
            recorded_paths(window)
        window.fem_page._preview = None
        window.fem_page.projection[1].xy_mm[0, 0, 1] = 1.
        with self.assertRaisesRegex(ValueError, "meet"):
            recorded_paths(window)
        window.fem_page.projection[1].source_ids[0] = 99
        with self.assertRaisesRegex(ValueError, "Missing"):
            recorded_paths(window)


if __name__ == "__main__":
    unittest.main()
