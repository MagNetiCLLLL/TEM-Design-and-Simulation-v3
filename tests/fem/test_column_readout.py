"""Changing the receiver keeps the same DPA exit states and fixed excitation."""
from types import SimpleNamespace
import unittest

import numpy as np

from temsim.fem.column_readout import collect, _Exit, _Plane, _receiver_geometry
from temsim.fem.projector_geometry import ProjectorGeometry
from temsim.fem.projector_transport import ProjectorTransport


class ReadoutTests(unittest.TestCase):
    def setUp(self):
        positions = dict(haadf=4., flu_screen=6., df=7., bf=8., camera=9.,
                         diffraction_lens=.4, intermediate_lens=.6,
                         projector_lens_1=.8, projector_lens_2=1.)
        self.g = ProjectorGeometry(0., "flu_screen", 6., 0., 5., None,
                                  ((0., 6., 2., "grounded_liner"),
                                   (2., 3., .75, "projection_chamber_dpa_aperture")),
                                  tuple(positions.items()))
        self.devices = {key: dict(signal_collection_surface="upstream_top_surface", outer_width_mm=2.,
                                 inner_diameter_mm=.6 if key in ("df", "haadf") else 0.,
                                 mechanical_footprint_shape=("square" if key == "camera" else
                                                             "annulus" if key in ("df", "haadf") else "disk"))
                        for key in ("haadf", "camera", "flu_screen", "df", "bf")}

    def test_drift_matches_direct_trace_and_obeys_stops(self):
        def setup(g):
            n = int(g.detector_z_mm)+1
            field = SimpleNamespace(z_mm=np.arange(n, dtype=float), radii_mm=np.arange(4.),
                                    names=["DL"], meta={}, bz_t_per_a=np.zeros((n, 1)),
                                    bz_t_per_a_r=np.zeros((n, 4, 1)))
            return ProjectorTransport(field, g, {"DL": 1.})
        initial = np.zeros((6, 4))
        initial[:, 2] = [0., .02, .1, .17, .23, .32]
        primary = setup(self.g)
        source = _Exit(primary)
        for receiver in self.devices:
            g = _receiver_geometry(self.g, receiver, self.devices)
            alternate = _Plane(source, g)
            def read(t):
                return t.trace(initial, 300000., canonical=True, keep=0)
            direct, measured = read(setup(g)), read(alternate)
            np.testing.assert_allclose(direct.final_mm, measured.final_mm, atol=1.e-13)
            np.testing.assert_array_equal(direct.hit, measured.hit)
            np.testing.assert_array_equal(direct.stop_index, measured.stop_index)
            self.assertEqual(g.detector_z_mm, self.g.planes_mm[receiver])
        self.assertEqual(len(source.states), 1)
        self.assertEqual(primary.geometry.detector, "flu_screen")
        primary.coeff[-1, 0, 0] = .001
        with self.assertRaisesRegex(ValueError, "field-free"):
            _Exit(primary)

    def test_dose_excludes_hole_and_outside_active_radius(self):
        pixels = np.zeros((20, 20))
        pixels[10, 10], pixels[10, 13], pixels[10, 18] = .4, .3, .2
        for receiver, inner, expected in (("df", .2, .3), ("bf", 0., .7), ("haadf", .5, 0.)):
            geometry = dict(detector=receiver, pitch_um=100., inner_mm=inner, outer_mm=.75)
            hits, missed = collect(geometry, pixels)
            self.assertAlmostEqual(hits.sum(), expected)
            self.assertAlmostEqual(missed+hits.sum(), .9)
        self.assertAlmostEqual(pixels.sum(), .9)
