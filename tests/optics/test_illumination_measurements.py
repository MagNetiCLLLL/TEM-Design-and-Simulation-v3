"""Regression checks for illumination calibration and full-population readout."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from temsim.editor_batch_gun import digest
from tools.nanoprobe_total_field.calibrate_coil_illumination import integrate, paraxial
from tools.nanoprobe_total_field.check_editor_batch_gui import specimen_metrics


class IlluminationMeasurements(unittest.TestCase):
    def test_uniform_solenoid_and_zero_field_drift(self):
        phase = np.array([[.03, .002, -.01, .004]])
        fields = np.zeros((41, 3))
        weight = np.ones(1)
        drift = integrate(phase, fields, weight, .05)
        np.testing.assert_allclose(drift[0], [.032, .002, -.006, .004], atol=1.e-14)
        for rate in (.16, -.16):
            fields[:, 0] = rate
            x, u = paraxial(fields[:, 0], .03, .002)
            expected = [.03*np.cos(rate) + .002*np.sin(rate)/rate,
                        .002*np.cos(rate) - .03*rate*np.sin(rate)]
            np.testing.assert_allclose([x, u], expected, atol=1.e-14)
            result = integrate(phase, fields, weight, .05)[0]
            omega = 2.*rate*np.sqrt(1. + .002**2 + .004**2)
            slope = .002 + .004j
            angle = np.exp(1j*omega)
            exact = (.03 - .01j) + slope*(angle-1)/(1j*omega)
            np.testing.assert_allclose(result[0]+1j*result[2], exact, rtol=0., atol=1.e-11)
            np.testing.assert_allclose(result[1]+1j*result[3], slope*angle, rtol=0., atol=1.e-11)

    def test_all_ids_and_weights_determine_diameters(self):
        with TemporaryDirectory() as directory:
            data = Path(directory)
            sample = np.zeros((4, 6))
            sample[:, 0] = [7.e-9, 8.e-9, 9.e-9, np.nan]
            source = dict(source_id=np.arange(4), weight=np.array([.1, .6, .1, .2]),
                          component=["bf", "df", "bf", "wall"], gun_exit=np.ones(4, bool))
            np.savez(data/"electrons.npz", sample=sample, **source)
            np.savez(data/"paths.npz", source_id=np.array([0]))
            result = dict(count=4, gun_exits=4, specimen=3, stops={"wall": 1},
                          detectors={"bf": 2, "df": 1, "haadf": 0},
                          paths_sha256=digest(data/"paths.npz"),
                          electrons_sha256=digest(data/"electrons.npz"))
            beam = specimen_metrics(data, result)
            self.assertAlmostEqual(beam["d50_nm"], 0.)
            self.assertAlmostEqual(beam["d95_nm"], 2.)
            self.assertAlmostEqual(beam["centre_nm"][0], 8.)
            with self.assertRaisesRegex(ValueError, "counts"):
                specimen_metrics(data, dict(result, detectors={"bf": 3}))
            with self.assertRaisesRegex(ValueError, "digest"):
                specimen_metrics(data, dict(result, electrons_sha256=""))
