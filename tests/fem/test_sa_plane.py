"""A solenoidal channel provides an analytic SA imaging and pencil reference."""
from dataclasses import replace
import json
import unittest

import numpy as np
from scipy.constants import c

from temsim.fem.projector_calibration import _nodes, calibrate
from temsim.fem.projector_field import ProjectorField
from temsim.fem.projector_geometry import ProjectorGeometry
from temsim.fem.projector_transport import ProjectorTransport
from temsim.fem.sa_plane import sa_check, validate_sa
from temsim.fem import image_column, sa_mount
from temsim.fem.profiles import default_fem_profile, load_profile
from temsim.physics.fei_tip_transport import REST_EV


class MountTests(unittest.TestCase):
    def test_fixed_mount_includes_thickness_and_preserves_other_parts(self):
        profile = load_profile(default_fem_profile())
        centre = sa_mount.Z_MM
        for detector in ("camera", "flu_screen"):
            for diameter in (None, 200.):
                original = image_column.geometry(profile, detector, selected_area_um=diameter)
                g = sa_mount.install(profile, original)
                self.assertEqual(g.planes_mm, original.planes_mm | {sa_mount.KEY: centre})
                self.assertEqual([s for s in g.stops if s[3] != sa_mount.KEY],
                                 [s for s in original.stops if s[3] != sa_mount.KEY])
                stops = [s for s in g.stops if s[3] == sa_mount.KEY]
                self.assertEqual(stops, [(centre-.1, centre+.1, .1, sa_mount.KEY)] if diameter else [])
                record = dict(geometry=g.summary(), sa_mount=sa_mount.mount_manifest())
                sa_mount.validate_mount(record)
                with self.assertRaises(ValueError):
                    sa_mount.validate_mount(dict(record, geometry=original.summary()))
                with self.assertRaises(ValueError):
                    sa_mount.install(profile, g)

    def test_obstructed_slide_is_rejected(self):
        profile = load_profile(default_fem_profile())
        g = image_column.geometry(profile, "camera")
        outside = replace(g, stops=g.stops+((1711., 1712., 1., "structure"),))
        self.assertIn((1711., 1712., 1., "structure"), sa_mount.install(profile, outside).stops)
        z = sa_mount.Z_MM
        g = replace(g, stops=g.stops+((z-.5, z+.5, 1., "structure"),))
        with self.assertRaisesRegex(ValueError, "Obstruction"):
            sa_mount.install(profile, g)


class SelectedAreaImageTests(unittest.TestCase):
    def setUp(self):
        self.energy = 300000.
        self.period = 11.123
        end = 5.*self.period
        geom = ProjectorGeometry(0., "camera", end, 0., 5., 2048,
                                 ((0., end, 5., "bore"),), (("selected_area_aperture", self.period),))
        z = np.linspace(0., end, 1025)
        axis = np.zeros((len(z), 5))
        k = .0005*c/np.sqrt(self.energy*(self.energy+2.*REST_EV))
        axis[:, 0] = np.pi/(self.period*k)
        r = np.arange(6.)
        self.field = ProjectorField(z, ("OL", "DL", "IL", "P1", "P2"), axis, np.ones(5),
                                    {}, r, np.repeat(axis[:, None, :], len(r), axis=1))
        self.solution = calibrate(self.field, geom, "imaging", target=1., rotation_deg=0.,
                                  drives=dict.fromkeys(self.field.names[1:], 0.), sa_plane=True)
        self.tracer = ProjectorTransport(self.field, geom, self.solution.currents_a, subdivide=2)
        self.cal = self.solution.report()

    def test_first_image_between_grid_points_and_independent_pencil(self):
        obs = self.tracer.obs.copy()
        self.assertNotIn(self.period, self.tracer.z)
        result = sa_check(self.tracer, self.cal)
        np.testing.assert_array_equal(self.tracer.obs, obs)
        self.assertAlmostEqual(result["image_z_mm"], self.period, places=8)
        self.assertAlmostEqual(result["pencil_error_mm"], 0., places=6)
        self.assertAlmostEqual(result["pencil_magnification"], 1., places=6)
        self.cal["sa_plane"] = result
        validate_sa(json.loads(json.dumps(self.cal, allow_nan=False)), self.tracer.geometry.planes_mm)
        with self.assertRaises(ValueError):
            validate_sa(self.cal, {"selected_area_aperture": self.period+.0003})

    def test_later_image_and_invalid_topology_fail(self):
        self.tracer.geometry = replace(self.tracer.geometry, _planes=(("selected_area_aperture", 2.*self.period),))
        with self.assertRaisesRegex(ValueError, "First image misses"):
            sa_check(self.tracer, self.cal)
        images = self.cal["intermediate_planes"]["images"]
        images[0]["a"] = 0.
        with self.assertRaisesRegex(ValueError, "nonzero gain"):
            sa_check(self.tracer, self.cal)
        images.pop(0)
        with self.assertRaisesRegex(ValueError, "four"):
            sa_check(self.tracer, self.cal)

    def test_pencil_detects_a_misreported_axial_location(self):
        displaced = self.period+.003
        self.tracer.geometry = replace(self.tracer.geometry, _planes=(("selected_area_aperture", displaced),))
        self.cal["intermediate_planes"]["images"][0]["z_mm"] = displaced
        with self.assertRaisesRegex(ValueError, "particle pencil"):
            sa_check(self.tracer, self.cal)

    def test_local_quadrature_keeps_foil_faces_and_downstream_nodes(self):
        g = self.tracer.geometry
        geom = replace(g, stops=g.stops+((11.023, 11.223, .05, "selected_area_aperture"),))
        regular = _nodes(self.field, geom, self.energy)[0]
        dense = _nodes(self.field, geom, self.energy, sa_plane=True)[0]
        self.assertTrue(np.isin(regular, dense).all())
        self.assertTrue(np.isin(geom.boundaries_mm, dense).all())
        np.testing.assert_array_equal(dense[dense > 41.], regular[regular > 41.])
        self.assertEqual(len(dense)-len(regular), 3*np.sum(regular < 40.))
