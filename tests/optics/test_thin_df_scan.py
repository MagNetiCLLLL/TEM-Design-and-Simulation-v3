"""Vacuum controls and charge accounting for the Thin Lens Si [110] scan."""
from collections import defaultdict
import unittest

import numpy as np
from scipy.constants import elementary_charge

from temsim.physics.beam_current import effective_source_current_a
from tools.validate_thin_df import _preview, accumulate, first_hits, line_test, shots, specimen_input, summary
from tools.validate_thin_normal import thin_normal_state


class ThinDFTests(unittest.TestCase):
    def test_scan_accepts_edge_pixel_but_rejects_uncalibrated_deflection(self):
        state = _preview()
        ac = state.ac_deflector
        edge = .5e-9*ac.scan_pixel_size_nm*ac.scan_pixels_x
        records = dict(z_mm=state.sample.z_mm, current_na=effective_source_current_a(state)*1.e9,
                       voltage_kv=state.beam_voltage_kv, weight=np.array([1., 3.]),
                       id=np.arange(2), alive=np.array([True, False]),
                       x_m=np.array([-edge, 2.*edge]), y_m=np.zeros(2),
                       tx_rad=np.zeros(2), ty_rad=np.zeros(2), energy_offset_ev=np.zeros(2))
        ray = specimen_input(records, state)
        self.assertAlmostEqual(ray["current_uA"].sum(), records["current_na"]*.25e-3)
        records["x_m"][0] = 2.*edge
        with self.assertRaisesRegex(ValueError, "outside GUI scan field"):
            specimen_input(records, state)

    def test_nominal_sites_cannot_be_reselected_to_maximize_contrast(self):
        line = np.full(25, 10000)
        line[[6, 18]] = [13000, 11000]
        self.assertTrue(line_test(line, .011)["bright"]["resolved"])
        dark = line_test(20000-line, .011)
        self.assertFalse(dark["bright"]["resolved"])
        self.assertTrue(dark["dark"]["resolved"])
        self.assertAlmostEqual(dark["dark"]["separation_pm"], 132.)
        line[18] = 10100
        self.assertFalse(line_test(line, .011)["bright"]["resolved"])
        line[[4, 20]] = 14000
        line[18] = 11000
        self.assertFalse(line_test(line, .011)["bright"]["resolved"])
        self.assertFalse(line_test(np.zeros(25), .011)["dark"]["resolved"])

    def test_numerical_loss_is_counted_separately_from_accepted_bins(self):
        channels = np.array([.8, .16, 0.])
        first = shots(np.random.default_rng(575), channels, 1.e6, 100)
        repeat = shots(np.random.default_rng(575), channels, 1.e6, 100)
        for a, b in zip(first, repeat):
            self.assertEqual(a.dtype.kind in "iu", True)
            np.testing.assert_array_equal(a, b)
        counts, lost = first
        np.testing.assert_array_equal(counts[:, 2], 0)
        self.assertLess(abs(lost.mean()-40000.), 120.)
        self.assertLess(abs(counts.sum(axis=1).mean()-960000.), 600.)
        with self.assertRaises(ValueError):
            shots(np.random.default_rng(0), np.array([1., .01]), 1.e6, 1)

    def test_only_first_hits_are_detected_and_through_hole_is_not_a_df_hit(self):
        state = thin_normal_state(1024)
        meta = dict(specimen_z_mm=state.sample.z_mm, thickness_nm=5., origin_xy_nm=[0., 0.])
        tx = np.array([.01, .017, .03, .05, .121])
        hit = first_hits(state, meta, tx, np.zeros_like(tx), 300000.)
        np.testing.assert_array_equal(hit["key"], ["bf", "", "df", "haadf", "projection_chamber_dpa_aperture"])
        images = defaultdict(lambda: np.zeros(25, dtype=np.int64))
        events = np.tile([1, 2, 4, 8, 16], (25, 1))
        accumulate(images, events, np.full(25, 32), hit,
                   next(p.z_mm for p in state.recording_planes if p.key == "df"))
        images = {k: v[None, :] for k, v in images.items()}
        data = summary(images, .011, .5)
        self.assertEqual(data["counts"]["incident"], 63*25)
        self.assertEqual(data["counts"]["df_plane"], 7*25)
        self.assertEqual(data["counts"]["df"], 4*25)
        self.assertAlmostEqual(data["mean_current_uA"]["df"], 8.e12*elementary_charge, places=13)
        images["haadf"][0, 0] += 1
        with self.assertRaises(ValueError):
            summary(images, .011, .5)
