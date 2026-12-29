"""Check measured Microprobe pupil samples and the legacy Nanoprobe stress cone."""
from types import SimpleNamespace
import unittest

import numpy as np

from tools.nanoprobe_total_field.zoom_pupil import measure, pupil_rows, sweep


class ZoomPupilTests(unittest.TestCase):
    def setUp(self):
        self.cal = dict(target=50000, energy_ev=300000., zoom=dict(target_rotation_deg=0.))
        self.receipt = dict(calibration=self.cal, illumination_mode="micro_probe",
                            illumination_alpha95_mrad=.48)
        self.field = dict(target=50000, illumination_mode="micro_probe", survey_cone_mrad=.48,
                          clear_diameter_um=.4)
        self.tracer = SimpleNamespace(trace=self.trace)
        self.launches = []

    def trace(self, states, energy, *, keep, check_turns):
        self.assertEqual(energy, self.cal["energy_ev"])
        self.assertTrue(check_turns)
        self.assertEqual(keep, 0)
        self.launches.append(states.copy())
        xy = self.cal["target"]*states[:, :2] + 10.*states[:, 2:]
        return SimpleNamespace(final_mm=xy, hit=np.ones(len(states), dtype=bool))

    def test_microprobe_samples_current_cone_at_axis_and_all_rims(self):
        for alpha in (.48, .193):
            self.receipt["illumination_alpha95_mrad"] = self.field["survey_cone_mrad"] = alpha
            rows = pupil_rows(self.tracer, self.receipt, .32, self.field)
            self.assertEqual(len(rows), 12)
            for i, (row, states) in enumerate(zip(rows, self.launches[-12:], strict=True)):
                angle = alpha*(1 + i//4)/3
                self.assertEqual(row["plane"], ("axis", "half_reference", "reference", "clear")[i%4])
                self.assertEqual(row["illumination_mode"], "micro_probe")
                self.assertAlmostEqual(row["tilt_mrad"], angle)
                self.assertEqual(row["paired"], 256)
                slopes = states.reshape(16, 17, 4)[:, :, 2:]
                self.assertTrue((slopes[:, 0] == 0.).all())
                np.testing.assert_allclose(np.linalg.norm(slopes[:, 1:], axis=2), np.tan(.001*angle))
                self.assertAlmostEqual(row["peak_nm"], 10.*np.tan(.001*angle)*1.e6/self.cal["target"])

    def test_microprobe_sweep_radii_and_actual_slopes(self):
        rows = sweep(self.tracer, self.cal, .4, receipt=self.receipt)
        self.assertEqual(len(rows), 15)
        states = self.launches[0].reshape(15, 256, 4)
        for i, row in enumerate(rows):
            self.assertAlmostEqual(row["radius_um"], .05*(i//3))
            self.assertAlmostEqual(row["tilt_mrad"], .16*(1 + i%3))
            self.assertEqual(row["hits"], 256)
            np.testing.assert_allclose(np.linalg.norm(states[i, :, :2], axis=1), row["radius_um"]*.001)
            np.testing.assert_allclose(np.linalg.norm(states[i, :, 2:], axis=1), np.tan(.001*row["tilt_mrad"]))

    def test_bad_or_unrelated_measurement_never_falls_back(self):
        for angle in (None, True, 0., -.1, np.nan, np.inf):
            data = dict(self.receipt, illumination_alpha95_mrad=angle)
            with self.assertRaisesRegex(ValueError, "alpha95"):
                measure(self.tracer, self.cal, .4, receipt=data)
        for changes in (dict(illumination_mode="nano_probe"), dict(survey_cone_mrad=.15), dict(target=10000)):
            with self.assertRaises(ValueError):
                pupil_rows(self.tracer, self.receipt, .32, dict(self.field, **changes))
        self.assertFalse(self.launches)

    def test_nanoprobe_keeps_stress_angle_and_original_sample_counts(self):
        receipt = dict(self.receipt, illumination_mode="nano_probe", illumination_alpha95_mrad=29.56)
        field = dict(self.field, illumination_mode="nano_probe", survey_cone_mrad=30.)
        rows = pupil_rows(self.tracer, receipt, .32, field)
        self.assertEqual([row["tilt_mrad"] for row in rows], [30.]*4)
        grid = sweep(self.tracer, self.cal, .4, receipt=receipt)
        self.assertEqual([row["tilt_mrad"] for row in grid], [10., 20., 30.]*4)
        self.assertEqual(measure(self.tracer, self.cal, .4)["tilt_mrad"], 30.)
