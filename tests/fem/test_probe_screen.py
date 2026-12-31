"""The geometric screen is independent of crossover and imaging evidence."""

from copy import deepcopy
import json
import unittest

from temsim.fem.probe_screen import legacy_screen as screen


def population():
    return dict(
        schema="temsim-population-trace-v1", emitted=100_000, sample=8,
        source_sampling=dict(method="paired_tip_archive"),
        geometric_probe=dict(sample=8, sample_pA=12., effective_rays=2.1, effective_source_pairs=1.1,
                             d95_nm=.136, rms_radius_nm=.068, alpha95_mrad=27.,
                             linear_focus=dict(d95_nm=.01, rms_radius_nm=.005)),
        gun_crossovers=dict(status="PASS"), relative_crossovers=dict(status="PASS"),
        large_angle_crossovers=dict(status="FAIL"), microprobe_crossovers=dict(status="UNRESOLVED"),
    )


class ArchivedV1ScreenTests(unittest.TestCase):
    """Only historical v1 replay should reproduce the former size/count thresholds."""
    def test_limits_are_inclusive_and_effective_counts_are_descriptive(self):
        for angle in (27., 33.):
            report = population()
            report["geometric_probe"]["alpha95_mrad"] = angle
            before = deepcopy(report)
            result = screen(report)
            self.assertEqual(report, before)
            self.assertEqual(result["status"], "PASS")
            self.assertEqual(result["statistics"]["effective_source_pairs"], 1.1)
            self.assertEqual(result["conjugacy_status"], "UNRESOLVED")
            self.assertEqual(result["imaging_status"], "UNRESOLVED")
            json.dumps(result, allow_nan=False)

    def test_each_requirement_can_fail_at_the_specimen_even_with_better_linear_focus(self):
        for name, value in (("emitted", 99_999), ("emitted", 100_001), ("d95_nm", .136001),
                            ("rms_radius_nm", .068001), ("alpha95_mrad", 26.99), ("alpha95_mrad", 33.01)):
            with self.subTest(name=name, value=value):
                report = population()
                target = report if name == "emitted" else report["geometric_probe"]
                target[name] = value
                result = screen(report)
                self.assertEqual(result["status"], "FAIL")
                self.assertEqual(result["criteria"][name]["status"], "FAIL")
                self.assertEqual(result["topology_status"], "PASS")

    def test_mode_and_missing_angular_gun_history_are_separate_from_geometry(self):
        report = population()
        for mode, expected in (("nano_probe", "PASS"), ("nano_probe_large_angle", "FAIL"),
                               ("micro_probe", "UNRESOLVED")):
            result = screen(report, mode)
            self.assertEqual(result["topology_status"], expected)
            self.assertEqual(result["status"], "PASS")
        report.update(gun_crossovers=None, source_sampling=dict(method="angular_quadrature"))
        angular = screen(report)
        self.assertEqual(angular["status"], "PASS")
        self.assertEqual(angular["gun_status"], "UNRESOLVED")
        self.assertEqual(angular["topology_status"], "UNRESOLVED")
        self.assertEqual(angular["column_status"], "PASS")
        with self.assertRaises(ValueError):
            screen(report, "unrecognised")

    def test_missing_nonphysical_or_nonfinite_measurements_never_pass(self):
        for value in (None, True, -.01, float("inf"), float("nan")):
            report = population()
            report["geometric_probe"]["d95_nm"] = value
            result = screen(report)
            self.assertEqual(result["status"], "UNRESOLVED")
            self.assertIsNone(result["criteria"]["d95_nm"]["value"])
            json.dumps(result, allow_nan=False)
        for change in (dict(sample=0), dict(sample=7), dict(schema="other"), dict(emitted=True)):
            self.assertEqual(screen(dict(population(), **change))["status"], "UNRESOLVED")
