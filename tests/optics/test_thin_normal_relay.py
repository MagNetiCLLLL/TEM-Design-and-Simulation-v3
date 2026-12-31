"""Analytic paraxial acceptance and imaging checks for the thin FEG relay."""
import unittest

import numpy as np

from temsim.optics.relative_crossovers import sampled_relative_crossover_report, state_regions
from temsim.physics.aperture_clipping import clip_segment
from temsim.physics.beam_statistics import transverse_beam_statistics
from temsim.physics.thin_optics import build_thin_plan, execute_thin_plan
from tools.validate_thin_normal import thin_normal_state


class ThinNormalRelayTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.state = state = thin_normal_state(1024)
        start = state.electron_gun.exit_plane_z_mm
        end = state.sample.upper_surface_z_mm
        grid = build_thin_plan(state, start, end).z_mm
        # A nearly collimated Mini-to-OL drift changes by less than one
        # float32 display unit per record. Use exact phase checkpoints.
        plan = build_thin_plan(state, start, end, checkpoint_z_mm=grid)
        # Two independent meridional pairs and their diagonals define a
        # paraxial cone. The 100k C1 r95 is 9.953 um. Keep the old 13 um
        # ring and straddle the new C2 edge at 50 / 2.65 um in the C1 plane.
        azimuth = np.arange(8) * np.pi / 4.
        c1_radius_m = np.repeat([9.95e-6, 13.e-6, 18.8e-6, 19.e-6], len(azimuth))
        r = c1_radius_m * np.tile(np.array([np.cos(azimuth), np.sin(azimuth)]), 4)
        slopes = r * 1.36035  # inverse metres
        x, y = r - (state.thin_lens_planes["condenser_lens_1"]["z_mm"] - start) * 1e-3 * slopes
        tx, ty = slopes
        *_, cp = execute_thin_plan(
            state, plan, x, tx, y, ty, energy_offset_ev=np.full(x.shape, .3))
        cls.z, cls.x, cls.tx, cls.y, cls.ty = cp.z_mm, cp.x_m, cp.tx_rad, cp.y_m, cp.ty_rad

    def test_c2_passes_the_inner_cone_and_stops_the_outer_cone(self):
        aperture = self.state.condenser_aperture_2
        self.assertTrue(aperture.enabled)
        self.assertAlmostEqual(aperture.radius_mm, .05)
        alive, blocked, keys = clip_segment(self.state, self.z, self.x, self.y)
        np.testing.assert_array_equal(alive, [True] * 24 + [False] * 8)
        np.testing.assert_array_equal(blocked[24:], np.full(8, aperture.z_mm))
        self.assertEqual(keys[24:], [aperture.key] * 8)

    def test_transmitted_cone_has_four_intermediate_waists_and_surface_focus(self):
        xy = np.stack((self.x[:, :8].T, self.y[:, :8].T), axis=-1)
        layout = sampled_relative_crossover_report(self.z, xy, np.ones(8), regions=state_regions(self.state))
        self.assertEqual(layout["status"], "PASS", layout)
        self.assertEqual(sum(len(v["waist_z_mm"]) for v in layout["intervals"].values()), 4)
        spot = transverse_beam_statistics(self.x[-1, :8], self.y[-1, :8],
                                         self.tx[-1, :8], self.ty[-1, :8])
        self.assertAlmostEqual(spot.convergence_95_mrad, 30., delta=1.)
        self.assertLess(abs(spot.waist_offset_m), 1e-9)
        self.assertLess(spot.radius_95_m, 5e-11)
