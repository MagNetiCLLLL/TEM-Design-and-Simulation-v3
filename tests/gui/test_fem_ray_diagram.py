"""Guard particle identity, stage handoffs and full-span FEM display."""
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.fem.projector import save_projection
from temsim.fem.projector_geometry import projector_geometry
from temsim.fem.ray_paths import FEMRayPaths, load_illumination_paths
from temsim.fem.relay import reference
from temsim.gui.joint_fem_page import JointFEMPage, _aperture_planes
from temsim.gui.projector_controls import _projection_tooltip, load_projection
from tools.nanoprobe_total_field.whole_ray_diagram import select_receiver


class FullDiagramTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with patch.dict("os.environ", {"QT_QPA_PLATFORM": "offscreen"}):
            cls.app = QApplication.instance() or QApplication([])
        cls.profile = load_profile(default_fem_profile())
        cls.screen = projector_geometry(cls.profile, "flu_screen")

    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.result = dict(field_sha256="field", sample=1, sample_nA=.005, gun_exit_z_mm=450.,
                           sample_z_mm=self.screen.sample_z_mm, landings_sha256="seed-A", gun_beam={})

    def read(self, **change):
        data = dict(field_sha="field", z_mm=[450., self.screen.sample_z_mm], groups=[3], source_ids=[8],
                    xy_mm=[[[.01, 0.], [0., 0.]]], gun_z_mm=[0., 18., 450.],
                    gun_groups=[3, 0], gun_source_ids=[8, 2],
                    gun_xy_mm=[[[0., 0.], [.03, 0.], [.01, 0.]], [[0., 0.], [.2, 0.], [np.nan, np.nan]]])
        path = self.folder / "paths.npz"
        np.savez(path, **(data | change))
        self.result["paths_sha256"] = sha256(path.read_bytes()).hexdigest()
        return load_illumination_paths(self.folder, self.result)

    def test_tip_and_column_share_one_exit_plane_and_never_extend_interceptions(self):
        rays = self.read()
        np.testing.assert_array_equal(rays.z_mm, [0., 18., 450., self.screen.sample_z_mm])
        np.testing.assert_array_equal(rays.xy_mm[0, :, 0], [0., .03, .01, 0.])
        self.assertTrue(np.isnan(rays.xy_mm[1, 2:]).all())
        with (self.folder / "paths.npz").open("ab") as stream:
            stream.write(b"unexpected")
        with self.assertRaisesRegex(ValueError, "completed trace"):
            load_illumination_paths(self.folder, self.result)
        for change in (dict(gun_source_ids=[7, 2]), dict(gun_groups=[2, 0]), dict(gun_z_mm=[1., 18., 450.]),
                       dict(gun_z_mm=[0., 18., 449.]), dict(xy_mm=[[[.02, 0.], [0., 0.]]])):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.read(**change)

    def test_reference_selection_supersedes_pending_session(self):
        page = JointFEMPage()
        self.addCleanup(page.close)
        options = ("nano_probe", {"count": 1234})
        page._trial_options = options
        self.assertTrue(page.shutdown())
        with patch.object(page, "_load_trace"):
            page.start()
            self.assertEqual(page._resume_illumination, options)
            # Leave and return again before the profile finishes loading.
            self.assertTrue(page.shutdown())
            page.start()
            self.assertEqual(page._resume_illumination, options)
            page.working_point.setCurrentIndex(1)
            self.assertIsNone(page._resume_illumination)
            page._resume_illumination = options
            page._restore()
            self.assertIsNone(page._resume_illumination)

    def test_apertures_follow_trial_diameters_and_translated_projector(self):
        from temsim.fem import image_cartridge, image_column

        geometry = image_cartridge.aperture(
            image_column.geometry(self.profile, "flu_screen", objective_um=50., selected_area_um=125.)
        ).summary()
        result = dict(illumination=dict(c1_diameter_um=200., foil_diameter_um=13.))
        planes = {k: (z, d, faces) for k, _, z, d, faces in _aperture_planes(self.profile, result, geometry)}
        self.assertNotIn("ol_cartridge", planes)
        self.assertEqual(planes["C1_aperture"][1], 200.)
        self.assertEqual(planes["condenser_aperture_2"][1], 13.)
        self.assertEqual(planes["objective_aperture"][:2], (1600.7, 50.))
        self.assertAlmostEqual(planes["selected_area_aperture"][0], 2424.4)
        self.assertEqual(planes["selected_area_aperture"][1], 125.)
        self.assertAlmostEqual(planes["projection_chamber_dpa_aperture"][0], 3186.9)
        self.assertTrue(all(lo < z < hi for z, _, (lo, hi) in planes.values()))

    def test_live_subset_preserves_matched_ids_rare_misses_and_all_planes(self):
        page = JointFEMPage()
        self.addCleanup(page.close)
        page.profile = self.profile
        page.result = self.result
        page.ray_paths = self.read()
        ids = np.arange(64)
        z = np.array([0., 451., self.screen.sample_z_mm])
        xyz = np.broadcast_to(ids[:, None, None], (64, 3, 2)).astype(float)
        front = FEMRayPaths(z, xyz, ids, np.full(64, 3))
        stops = np.full(64, 4)
        stops[1] = 5
        back = FEMRayPaths(np.linspace(z[-1], self.screen.detector_z_mm, 3), xyz, ids, stops)
        preview = dict(geometry=self.screen.summary(), calibration={}, preview_only=True,
                       field=dict(peak_z_mm=self.screen.lens_z_mm))
        page._draw_rays(preview=(front, (preview, back)))
        self.assertIn("16 drawn", page.heading.text())
        incident, hits, misses = [page._curves[g].yData.reshape(-1, 4)[:, :-1] for g in (3, 4, 5)]
        self.assertEqual(incident.shape, (16, 3))
        np.testing.assert_array_equal(misses, [[1., 1., 1.]])
        np.testing.assert_array_equal(incident, np.vstack((hits, misses)))
        np.testing.assert_array_equal(incident, xyz[incident[:, 0].astype(int), :, 0])
        self.assertEqual(len(page._preview[0].source_ids), 64)

    def test_live_interceptions_keep_axes_and_stop_before_the_specimen(self):
        page = JointFEMPage()
        self.addCleanup(page.close)
        page.profile, page.result = self.profile, self.result
        page.ray_paths = self.read()
        z = page.ray_paths.z_mm
        exit_z = np.linspace(z[-1], self.screen.detector_z_mm, 3)
        ids = np.arange(64)
        preview = dict(geometry=self.screen.summary(), calibration={}, preview_only=True,
                       field=dict(peak_z_mm=self.screen.lens_z_mm))

        def packet(lost, missed=()):
            up = np.broadcast_to(ids[:, None, None], (64, len(z), 2)).astype(float)
            down = np.broadcast_to(ids[:, None, None], (64, len(exit_z), 2)).astype(float)
            up[lost, -2:] = np.nan
            down[lost] = np.nan
            down[list(missed), -1] = np.nan
            front, back = np.full(64, 3), np.full(64, 4)
            front[lost] = back[lost] = 6
            back[list(missed)] = 5
            return FEMRayPaths(z, up, ids, front), (preview, FEMRayPaths(exit_z, down, ids, back))

        page._draw_rays(preview=packet([]))
        zoom = page.plot.viewRange()
        hit_curve = page._curves[4]
        with patch.object(page.plot, "clear", side_effect=AssertionError("static scene rebuilt")):
            page._draw_rays(preview=packet([1], [2]))
            self.assertIs(hit_curve, page._curves[4])
            self.assertEqual(set(page._curves), {3, 4, 5, 6})
            self.assertIn("1/64 preview rays stopped before specimen", page.heading.text())
            self.assertIn("15 drawn", page.heading.text())
            self.assertFalse(page._curves[6].isVisible())
            page.arrivals.click()
            self.assertTrue(page._curves[6].isVisible())
            self.assertIn("16 drawn", page.heading.text())
            np.testing.assert_array_equal(page._curves[6].yData, [1., 1., np.nan, np.nan, np.nan])
            np.testing.assert_array_equal(page._curves[5].yData, [2., 2., np.nan, np.nan])
            self.assertEqual(page._curves[3].yData.size, 15 * (len(z) + 1))
            partial = packet([1, 2])
            partial[0].groups[1] = partial[1][1].groups[1] = 7
            page._draw_rays(preview=partial)
            self.assertEqual(set(page._curves), {3, 4, 6, 7})
            self.assertIn("1/64 off-axis paths incomplete", page.heading.text())
            self.assertIn("1/64 preview rays stopped", page.heading.text())
            page.arrivals.click()
            page._draw_rays(preview=packet(ids))
            self.assertEqual(set(page._curves), {6})
            self.assertTrue(page._curves[6].isVisible())
            self.assertFalse(page.arrivals.isEnabled())
            self.assertEqual(page.plot.viewRange(), zoom)
            page.fit.click()
            self.assertGreaterEqual(page.plot.viewRange()[0][-1], exit_z[-1])
            page._draw_rays(preview=packet([]))
            self.assertEqual(set(page._curves), {3, 4})
            self.assertTrue(page.arrivals.isEnabled())
            self.assertNotIn("stopped", page.heading.text())

    def test_full_screen_is_default_and_rejects_stale_landings(self):
        page = JointFEMPage()
        self.addCleanup(page.close)
        self.assertEqual(page.projector.mode.currentData(), ("diffraction", "flu_screen"))
        page.profile = self.profile
        page.result = self.result
        page.ray_paths = self.read()
        page._draw_rays()
        self.assertFalse(page._curves)  # No partial diagram while waiting for the projection.
        geometry = self.screen
        folder = self.folder / "screen"
        data = dict(reference=reference(self.profile), incident_sha256="field", incident_landings_sha256="seed-A",
                    validation=dict(status="PASS"), calibration=dict(mode="diffraction", target=50.),
                    specimen_rays=1, detector_rays=1, detector_pA=5., geometry=geometry.summary(),
                    field=dict(peak_z_mm=geometry.lens_z_mm, material_model="linear", compact=False))
        arrays = dict(source_ids=[8], all_ids=[8], all_hit=[True], hit=[True], current_uA=[5.e-6],
                      z_mm=[geometry.sample_z_mm, geometry.detector_z_mm], xy_mm=[[[0., 0.], [.1, 0.]]],
                      final_mm=[[.1, 0.]])
        save_projection(folder, data, arrays)
        result = self.result | {"illumination": {}}
        args = (folder, self.profile, result, page.ray_paths, "diffraction", "flu_screen", 50.)
        page._overlay(load_projection(*args))
        apertures = {item.aperture_key: item for item in page.plot.getPlotItem().items
                     if hasattr(item, "aperture_key")}
        self.assertEqual(len(apertures), 7)
        for key, z in (("gun_aperture", 24.), ("C1_aperture", 445.),
                       ("condenser_aperture_2", 765.), ("condenser_aperture_3", 1010.),
                       ("projection_chamber_dpa_aperture", self.screen.planes_mm["projection_chamber_dpa_aperture"])):
            line = apertures[key]
            self.assertAlmostEqual(line.value(), z)
            self.assertEqual(line.pen.style(), Qt.PenStyle.DashLine)
            self.assertIn("Inserted", line.toolTip())
            self.assertEqual(line.label.toolTip(), line.toolTip())
        self.assertIn("100 µm", apertures["condenser_aperture_2"].toolTip())
        for key in ("objective_aperture", "selected_area_aperture"):
            self.assertIn("[out]", apertures[key].label.format)
            self.assertIn("Retracted", apertures[key].toolTip())
        self.assertEqual(set(page._curves), {0, 3, 4})
        self.assertFalse(page._curves[0].isVisible())
        self.assertFalse(hasattr(page, "incident_plot"))
        self.assertEqual(page.beam_panel.tabs.tabText(0), "Position X-Y")
        self.assertTrue(page.beam_panel.isEnabled())
        page.beam_panel.receiver.click()
        self.assertAlmostEqual(page.plane_cursor.value(), geometry.detector_z_mm)
        page.beam_panel.specimen.click()
        self.assertAlmostEqual(page.plane_cursor.value(), geometry.sample_z_mm)
        view = page.plot.getViewBox()
        view.setRange(xRange=(620., 690.), yRange=(-.1, .15), padding=0.)
        zoom = view.viewRange()
        before = page._curves[4].yData.copy()
        page.projection_controls.slider.setValue(651)
        self.assertEqual(view.viewRange(), zoom)
        self.assertFalse(np.allclose(page._curves[4].yData, before, equal_nan=True))
        page.projection_controls.yz.click()
        self.assertEqual(view.viewRange(), zoom)
        page.view_controls_scroll.references.click()
        self.assertFalse(any(line.isVisible() for line in apertures.values()))
        self.assertTrue(page.plane_cursor.isVisible())
        self.assertEqual(view.viewRange(), zoom)
        page.view_controls_scroll.references.click()
        self.assertTrue(all(line.isVisible() for line in apertures.values()))
        page.arrivals.click()
        self.assertTrue(page._curves[0].isVisible())
        self.assertEqual(view.viewRange(), zoom)
        page.arrivals.click()
        page.fit.click()
        self.assertLessEqual(view.viewRange()[0][0], 0.)
        self.assertGreaterEqual(view.viewRange()[0][1], geometry.detector_z_mm)
        self.assertAlmostEqual(np.nanmin(page._curves[3].xData), 0.)
        self.assertAlmostEqual(np.nanmax(page._curves[4].xData), geometry.detector_z_mm)
        # Old projections have no planes. With fresh metadata only specimen
        # images get amber lines. Diffraction planes are in the tooltip.
        report, rays = page.projection
        report["calibration"].update(currents_a={}, intermediate_planes=dict(
            images=[dict(z_mm=1700., a=-55.)], diffraction=[dict(z_mm=2000., b_mm=-2.)]))
        report.update(energy_source="nominal", scope="test")
        page._overlay((report, rays))
        text = _projection_tooltip(report, "linear")
        self.assertIn("B = 0", text)
        self.assertIn("A = 0", text)
        self.assertIn("|B| = 2 mm", text)
        images = [item for item in page.plot.getPlotItem().items if "Paraxial specimen image " in item.toolTip()]
        self.assertEqual([line.value() for line in images], [1700.])
        self.assertIn("|A| = 55 ×", images[0].toolTip())
        page.view_controls_scroll.references.click()
        self.assertFalse(images[0].isVisible())
        page.view_controls_scroll.references.click()
        self.assertTrue(images[0].isVisible())

        # Keep the static apertures and zoom while replacing both ray sections.
        # Previously measured image planes must stay hidden on provisional data.
        up = page.ray_paths
        selected = up.groups == 3
        front = FEMRayPaths(up.z_mm, up.xy_mm[selected], up.source_ids[selected], up.groups[selected])
        preview = dict(report, calibration={}, preview_only=True)
        curve = page._curves[4]
        self.assertTrue(curve.curve.opts["antialias"])
        before = curve.xData.copy(), curve.yData.copy()
        view.setRange(xRange=(620., 690.), yRange=(-.1, .15), padding=0.)
        zoom = view.viewRange()
        page._draw_rays(preview=(front, (preview, rays)))
        self.assertIs(page._curves[4], curve)
        self.assertFalse(curve.curve.opts["antialias"])
        np.testing.assert_array_equal(curve.xData, before[0])
        np.testing.assert_array_equal(curve.yData, before[1])
        self.assertEqual(set(page._curves), {3, 4})
        self.assertEqual(view.viewRange(), zoom)
        self.assertFalse(page.plane_cursor.isVisible())
        self.assertFalse(page.beam_panel.isEnabled())
        self.assertTrue(page.probe_details.sizePolicy().retainSizeWhenHidden())
        self.assertIn("Full counts pending", page.heading.text())
        page.view_controls_scroll.references.click()
        page.view_controls_scroll.references.click()
        self.assertFalse(images[0].isVisible())
        self.assertFalse(page._reuse_live_axes((front, (dict(preview, geometry={}), rays))))
        page._overlay((report, rays))
        self.assertFalse(page.probe_details.sizePolicy().retainSizeWhenHidden())
        self.assertTrue(all(c.curve.opts["antialias"] for c in page._curves.values()))
        self.assertTrue(page.plane_cursor.isVisible())
        self.assertTrue(page._image_planes[0].isVisible())
        self.assertTrue(page.beam_panel.isEnabled())
        # A compact first packet must reuse the full reference axes only
        # when the sampled IDs agree in both halves of the diagram.
        ids = np.arange(64)
        pick = np.linspace(0, 63, 16, dtype=int)
        def paths(z, source, group):
            return FEMRayPaths(z, np.zeros((len(source), len(z), 2)),
                               source, np.full(len(source), group))
        page._scene_projection = report, paths(rays.z_mm, ids, 4)
        compact = dict(preview, compact=True)
        short = paths(front.z_mm, ids[pick], 3)
        reversed_back = paths(rays.z_mm, ids[pick][::-1], 4)
        self.assertFalse(page._reuse_live_axes((short, (compact, reversed_back))))
        self.assertTrue(page._reuse_live_axes((short, (compact, paths(rays.z_mm, ids[pick], 4)))))
        self.assertIn("16 drawn", page.heading.text())
        report["calibration"]["cs_corrector"] = {"z_mm": 1625.}
        page._overlay((report, rays))
        correction = [item for item in page.plot.getPlotItem().items if "Equivalent projection" in item.toolTip()]
        self.assertEqual([line.value() for line in correction], [1625.])
        del report["calibration"]["cs_corrector"]
        from temsim.fem.image_column import CENTRES
        report["calibration"]["image_corrector"] = dict(z_mm=CENTRES, currents_a=dict.fromkeys(CENTRES, 1.))
        page._overlay((report, rays))
        self.assertFalse(any("Equivalent projection" in item.toolTip() for item in page.plot.getPlotItem().items))
        stages = [item for item in page.plot.getPlotItem().items if "Image corrector" in item.toolTip()]
        self.assertEqual([line.value() for line in stages], list(CENTRES.values()))
        self.assertEqual(sum("hexapole" in line.toolTip() for line in stages), 2)
        hp = page._image_markers["HP1"][0]
        page._set_image_currents({"HP1": 0.}, live=True)
        self.assertIn("Preview +0 A", hp.toolTip())
        page._set_image_currents({"HP1": -.12}, live=True)
        self.assertIn("Preview -0.12 A", hp.toolTip())
        self.assertEqual(report["calibration"]["image_corrector"]["currents_a"]["HP1"], 1.)
        from temsim.fem import image_cartridge
        report["calibration"]["physical_objective"] = True
        report["calibration"]["image_corrector"]["cartridge_A"] = dict.fromkeys(image_cartridge.COILS, 1.)
        report["geometry"] = image_cartridge.aperture(self.screen).summary()
        page._overlay((report, rays))
        trim, = (item for item in page.plot.getPlotItem().items if "Objective post-field cartridge" in item.toolTip())
        self.assertEqual(trim.label.format, "OL field trim")
        self.assertAlmostEqual(trim.value(), 1605.11)
        self.assertIn("42 windings", trim.toolTip())
        self.assertIn("fixed bore Ø 0.7 mm", trim.toolTip())
        self.assertFalse(hasattr(trim, "aperture_key"))
        page.arrivals.setChecked(False)
        self.assertTrue(page._curves[0].isVisible())
        page._overlay(None)
        self.assertFalse(page._curves)
        result["landings_sha256"] = "seed-B"
        with self.assertRaisesRegex(ValueError, "disagree"):
            load_projection(*args)

    def test_corrector_must_be_on_a_recorded_trajectory_plane(self):
        camera = projector_geometry(self.profile, "camera")
        z = camera.sample_z_mm
        folder = self.folder / "imaging"
        data = dict(reference=reference(self.profile), incident_sha256="field", validation=dict(status="PASS"),
                    calibration=dict(mode="imaging", target=100000., branch="normal-b-projection-v2",
                                     cs_corrector=dict(z_mm=1625.)),
                    specimen_rays=1, detector_rays=1, detector_pA=5., geometry=camera.summary(),
                    field=dict(material_model="linear", compact=False,
                               post_objective=dict(z_mm=[z, z+1., z+2.], before_t=[-1., -.5, 0.],
                                                   after_t=[-1., -.45, 0.])))
        arrays = dict(source_ids=[8], hit=[True], z_mm=[z, 1631., camera.detector_z_mm],
                      xy_mm=[[[0., 0.], [0., 0.], [.1, 0.]]])
        save_projection(folder, data, arrays)
        with self.assertRaisesRegex(ValueError, "omit the projection Cs corrector"):
            load_projection(folder, self.profile, self.result, self.read(), "imaging", "camera", 100000.)

        from temsim.fem import image_column
        camera = image_column.geometry(self.profile, "camera")
        stage = dict(z_mm=image_column.CENTRES, currents_a=dict.fromkeys(image_column.CENTRES, 1.))
        data["geometry"] = camera.summary()
        del data["calibration"]["cs_corrector"]
        data["calibration"].update(branch="normal-b-projection-v3", image_corrector=stage)
        data["field"].update(image_insert=stage, round_transfer_A=dict.fromkeys(image_column.ROUND, 1.))
        for omit in ("TL12", "HP2", None):
            folder = self.folder / str(omit)
            points = [v for k, v in image_column.CENTRES.items() if k != omit]
            arrays.update(z_mm=[z, *points, camera.detector_z_mm],
                          xy_mm=[[[0., 0.]]*(len(points)+1)+[[.1, 0.]]])
            save_projection(folder, data, arrays)
            args = (folder, self.profile, self.result, self.read(), "imaging", "camera", 100000.)
            if omit:
                with self.assertRaisesRegex(ValueError, "omit a physical image corrector plane"):
                    load_projection(*args)
            else:
                _, rays = load_projection(*args)
                np.testing.assert_array_equal(rays.z_mm[1:-1], list(image_column.CENTRES.values()))

    def test_full_diagram_uses_the_selected_receiver_and_default_scale(self):
        page = JointFEMPage()
        self.addCleanup(page.close)
        bar = page.projector
        with self.assertRaises(ValueError):
            select_receiver(bar, imaging=True, diffraction_camera=True)
        for kwargs, mode, detector, target in [
            ({"diffraction_camera": True}, "diffraction", "camera", 50.),
            ({"imaging": True}, "imaging", "camera", 100000.),
            ({}, "diffraction", "flu_screen", 50.),
        ]:
            with self.subTest(receiver=detector, mode=mode), patch("temsim.gui.projector_controls.QProcess.start") as start:
                bar.reset()
                self.assertEqual(select_receiver(bar, **kwargs), (mode, detector))
                bar.bind(default_fem_profile(), self.profile, self.result, self.read(), self.folder)
                args = start.call_args.args[1]
                self.assertEqual(args[args.index("--mode")+1], mode)
                self.assertEqual(args[args.index("--detector")+1], detector)
                self.assertEqual(float(args[args.index("--target")+1]), target)
                self.assertEqual(args[args.index("--incident")+1], str(self.folder))
                self.assertNotIn("--reference", args)
