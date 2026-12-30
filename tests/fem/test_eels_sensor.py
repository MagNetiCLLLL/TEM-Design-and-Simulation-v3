"""Indirect EELS strip calibration, finite edges and readout semantics."""

import json
import unittest

import numpy as np
from scipy.special import ndtri

from temsim.fem.eels import channels
from temsim.fem.eels_sensor import READ_NOISE_E, sensor, verify_sensor


def _case(x_px, y_px=0.0, dispersion=0.1):
    n = 2048
    x = np.asarray(x_px, dtype=float) * 0.014
    y = np.broadcast_to(y_px, x.shape) * 0.014
    pixel, counts = channels(x, y, 0.014, n, 0.8)
    # Place the reference pencil at the centre of channel 1024.
    return (
        dict(pitch_um=14.0, active_height_mm=0.8, detected=int(counts.sum())),
        dict(
            detector_x_mm=x,
            detector_y_mm=y,
            pixel=pixel,
            counts=counts,
            loss_axis_ev=(np.arange(n) - n / 2) * dispersion,
        ),
    )


class EELSSensorTests(unittest.TestCase):
    def test_subpixel_hits_and_finite_strip(self):
        centred = sensor(*_case([0.5]), read_noise_e=0.0)[1]["psf_e"]
        boundary = sensor(*_case([0.0]), read_noise_e=0.0)[1]["psf_e"]
        self.assertGreater(centred[1024], centred[1023])
        self.assertAlmostEqual(boundary[1024], boundary[1023], places=10)
        self.assertAlmostEqual(boundary.sum(), 1.0, places=9)
        # The geometric hit still exists at the edge even if half the PSF is lost.
        info, edge = sensor(*_case([-1024.0, np.nan, 1024.0, 2048.0]), read_noise_e=0.0)
        self.assertEqual(info["detected"], 1)
        self.assertAlmostEqual(edge["psf_e"].sum(), 0.5, places=9)
        self.assertEqual(edge["psf_e"][-1], 0.0)
        _, top = sensor(*_case([0.5], 0.4 / 0.014), read_noise_e=0.0)
        self.assertAlmostEqual(top["psf_e"].sum(), 0.5, places=9)

    def test_dark_frame_reproducible_signed_noise_and_no_hits(self):
        empty = _case([np.nan])
        r, a = sensor(*empty)
        _, repeat = sensor(*empty)
        self.assertIsNone(r["fwhm_ev"])
        self.assertEqual(r["peaks"], [])
        self.assertEqual(r["signal_e"], 0.0)
        np.testing.assert_array_equal(a["readout_e"], a["noise_e"])
        np.testing.assert_array_equal(a["readout_e"], repeat["readout_e"])
        self.assertAlmostEqual(np.std(a["noise_e"]), READ_NOISE_E, delta=0.04)
        self.assertLess(a["readout_e"].min(), 0.0)
        self.assertFalse(np.array_equal(a["noise_e"], sensor(*empty, seed=129)[1]["noise_e"]))
        json.dumps(r, allow_nan=False)

    def test_zero_response_limit_does_not_resample_arrivals(self):
        r, a = _case(np.repeat([0.2, 1.0, -3.0, np.nan], [8713, 671, 56, 3]))
        _, ideal = sensor(r, a, psf_fwhm_px=0.0, read_noise_e=0.0)
        np.testing.assert_array_equal(a["counts"], ideal["readout_e"])
        _, signal = sensor(r, a)
        np.testing.assert_array_equal(signal["readout_e"], signal["psf_e"] + signal["noise_e"])
        self.assertAlmostEqual(signal["psf_e"].sum(), r["detected"], places=6)

    def test_reference_indirect_detector_and_finer_sampling(self):
        # Quantile grid avoids Monte Carlo variation in the literature comparison.
        losses = ndtri((np.arange(10001) + 0.5) / 10001) * 0.6 / np.sqrt(8 * np.log(2))
        for dispersion, half, tenth in ((0.5, 1.5, 4.5), (0.125, 0.75, 1.75)):
            case = _case(0.5 + losses / dispersion, dispersion=dispersion)
            info, _ = sensor(*case, read_noise_e=0.0)
            self.assertAlmostEqual(info["fwhm_ev"], half, delta=0.07)
            self.assertAlmostEqual(info["fwtm_ev"], tenth, delta=0.07)
            self.assertGreater(info["fwhm_ev"], info["raw_fwhm_ev"])

    def test_calibration_peaks_can_merge_despite_distinct_physical_hits(self):
        r, a = _case(np.repeat([0.5, 3.5, 6.5], 2000), dispersion=0.25)
        s, extra = sensor(r, a, lines_ev=[0.0, 0.75, 1.5])
        self.assertTrue(s["raw_calibration"]["resolved"])
        self.assertFalse(s["calibration"]["resolved"])
        info, comparison = sensor(r, a, lines_ev=[1.0, 2.0, 3.0])
        self.assertFalse(info["calibration"]["resolved"])
        np.testing.assert_array_equal(extra["readout_e"], comparison["readout_e"])
        r, a = _case(np.repeat([0.5, 25.5, 50.5], 2000), dispersion=0.03)
        info, _ = sensor(r, a, lines_ev=[0.0, 0.75, 1.5])
        self.assertTrue(info["calibration"]["resolved"])

    def test_slit_evaluation_is_independent_of_signal_and_weights(self):
        r, a = _case([0.5, 2.0, 3.0, np.nan, np.nan, np.nan])
        a["slit_x_mm"] = np.array([0.0, 0.0, 0.01, 0.02, 0.01, np.nan])
        r.update(slit_ev=0.8, centre_ev=1.0)
        truth = [1.0, 0.9, 2.0, 0.0, 1.1, 0.99]
        s, result = sensor(r, a, loss_ev=truth, weights=[1.0, 1.0, 8.0, 4.0, 3.0, 2.0])
        metrics = s["selection"]
        self.assertEqual(metrics["target_detected"], 2)
        self.assertEqual(metrics["target_at_slit"], 3)
        self.assertAlmostEqual(metrics["purity"], 2 / 3)
        self.assertAlmostEqual(metrics["transmission"], 2 / 3)
        self.assertAlmostEqual(metrics["leakage"], 0.5)
        self.assertAlmostEqual(metrics["weighted"]["purity"], 0.2)
        self.assertEqual(result["weighted_counts"].sum(), 10.0)
        self.assertEqual(a["counts"].sum(), 3)
        np.testing.assert_array_equal(result["readout_e"], sensor(r, a)[1]["readout_e"])
        self.assertIsNone(s["fwhm_ev"])
        json.dumps(s, allow_nan=False)

    def test_invalid_data_cannot_replace_response(self):
        r, a = _case([0.1, 0.2, 1.3])
        for kwargs in (
            dict(read_noise_e=-1.0),
            dict(psf_fwhm_px=np.nan),
            dict(weights=[1, 2]),
            dict(lines_ev=[1.0, 1.0]),
        ):
            with self.assertRaises(ValueError):
                sensor(r, a, **kwargs)
        with self.assertRaises(ValueError):
            sensor(r, dict(a, counts=a["counts"] + 1))
        with self.assertRaises(ValueError):
            sensor(r, dict(a, pixel=a["pixel"][::-1]))

    def test_recount_verifies_noisy_spectrum_and_metadata(self):
        r, a = _case(np.repeat([0.5, 25.5, 50.5], 2000), dispersion=0.03)
        meta, data = sensor(r, a, lines_ev=[0.0, 0.75, 1.5], seed=209, weights=np.ones(6000))
        r["sensor"] = json.loads(json.dumps(meta))
        a.update(data)
        self.assertEqual(verify_sensor(r, a, weights=np.ones(6000)), meta)
        with self.assertRaises(ValueError):
            verify_sensor(r, a)
        with self.assertRaises(ValueError):
            verify_sensor(r, dict(a, readout_e=a["readout_e"] + 1.0), weights=np.ones(6000))
        r["sensor"]["fwhm_ev"] = 1.0
        with self.assertRaises(ValueError):
            verify_sensor(r, a, weights=np.ones(6000))
