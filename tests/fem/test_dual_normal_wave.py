"""Matched tip launches may transmit different positive currents at the C2 foil."""
from copy import deepcopy
import unittest

from tools.nanoprobe_total_field.dual_normal_wave import compare, validate_source
from tools.nanoprobe_total_field.normal_wave import (
    DUAL_SEEDS, EXTENDED_DUAL_SEEDS, FOUR_DUAL_SEEDS, dual_seeds, pool,
)


def beam(field):
    rows = [dict(seed=s, launches=2097152, base_gun_exit=115000, gun_cache_sha256=str(s),
                 sample_pA=770.+j) for j, s in enumerate(DUAL_SEEDS)]
    return dict(source=dict(runs=rows, sample=3200000, count=4194304, base_count=262144,
                            azimuths=16, sample_pA=770.5), geometry="split_return", foil_diameter_um=100.,
                field_sha256=field, validation=[dict(waists_mm=[600., 1030., 1212., 1502.]) for _ in rows],
                sample_z_mm=1599.2, ray=dict(alpha95_mrad=29.3),
                wave=dict(alpha95_mrad=29.2, modes=128, sample_pA=770.5, pixels=1536, pitch_nm=.004,
                          map_order=9, phase_order=12, chromatic_order=3, tails={"1.00": dict(peak_pA_nm2=3.)}),
                aberrations=dict(order_rms_nm={str(i): .001*i for i in range(1, 10)}, sixfold_rms_nm=.04),
                continuous=dict(d50_nm=.15, d95_nm=.8,
                                outer={r:dict(current_pA=5.) for r in ("0.50", "1.00", "2.00")}))


def four_beam(field):
    result = beam(field)
    src = result["source"]
    src.update(count=8388608, sample=6400000, base_count=524288)
    src["runs"] = [dict(src["runs"][0], seed=s, gun_cache_sha256=str(s), sample=1600000,
                        sample_pA=770.5) for s in FOUR_DUAL_SEEDS]
    result["validation"] = [deepcopy(result["validation"][0]) for _ in src["runs"]]
    result["wave"]["fwhm_nm"] = .051
    result["aberrations"]["threefold_rms_nm"] = .017
    return result


class DualWaveTests(unittest.TestCase):
    def test_four_source_scrambles_share_the_same_flux_scale(self):
        self.assertEqual(dual_seeds(), DUAL_SEEDS)
        self.assertEqual(dual_seeds(extended=True), EXTENDED_DUAL_SEEDS)
        self.assertEqual(dual_seeds(four=True), (29041, 36960, 44879, 52798))
        with self.assertRaises(ValueError):
            dual_seeds(four=True, extended=True)
        with self.assertRaises(ValueError):
            pool(None, None, four=True)
        src = four_beam("B")["source"]
        runs = [dict(source_sha256="tip", solution_sha256="sol", electrode_request_sha256="req",
                     sample_z_mm=1599.2, field_sha256="B", relay_sha256="set", emitted_nA=15000.,
                     emitted=r["launches"], sample=r["sample"], C2_transmitted=r["sample"],
                     gun_exit=1800000, gun_exit_nA=10., source_sampling=r, sample_nA=.7705)
                for r in src["runs"]]
        validate_source(src, runs, four=True)
        with self.assertRaises(ValueError):
            validate_source(src, runs, extended=True)
        with self.assertRaises(ValueError):
            validate_source(src, runs[:-1], four=True)
        with self.assertRaises(ValueError):
            validate_source(dict(src, sample_pA=3082.), runs, four=True)
        with self.assertRaises(ValueError):
            validate_source(src, [*runs[:-1], runs[0]], four=True)

    def test_four_scramble_comparison_uses_continuous_d95_and_threefold(self):
        a, b = four_beam("first"), four_beam("second")
        b["aberrations"]["threefold_rms_nm"] = .014
        result = compare(a, b)
        self.assertEqual(result["after"]["threefold_pm"], 14.)
        self.assertEqual(result["before"]["fwhm_pm"], 51.)
        b["continuous"]["d95_nm"] = .799
        self.assertEqual(compare(a, b)["after"]["d95_pm"], 799.)
        for value in (.80000001, float("nan"), 0.):
            b["continuous"]["d95_nm"] = value
            with self.subTest(d95=value), self.assertRaisesRegex(ValueError, "D95"):
                compare(a, b)
        b["continuous"]["d95_nm"] = .799
        b["aberrations"]["threefold_rms_nm"] = float("nan")
        with self.assertRaisesRegex(ValueError, "threefold"):
            compare(a, b)

    def test_four_scrambles_cannot_compensate_one_current_loss_with_another_gain(self):
        a, b = four_beam("first"), four_beam("second")
        b["source"]["runs"][0]["sample_pA"] += .25
        b["source"]["runs"][-1]["sample_pA"] -= .25
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_extended_pool_checks_the_third_scramble_and_fwhm(self):
        a = beam("first")
        src = a["source"]
        src.update(count=6291456, sample=4800000, base_count=393216)
        src["runs"].append(dict(src["runs"][0], seed=EXTENDED_DUAL_SEEDS[-1],
                                gun_cache_sha256="third", sample_pA=770.5))
        for run in src["runs"]:
            run["sample"] = 1600000
        a["validation"].append(deepcopy(a["validation"][0]))
        a["wave"]["fwhm_nm"] = .049
        b = deepcopy(a)
        b["field_sha256"] = "second"
        self.assertEqual(compare(a, b)["after"]["fwhm_pm"], 49.)
        for key, value in (("seed", 17), ("sample", 1600032), ("sample_pA", 770.)):
            broken = deepcopy(b)
            broken["source"]["runs"][-1][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(a, broken)
        b["wave"]["fwhm_nm"] = float("nan")
        with self.assertRaises(ValueError):
            compare(a, b)

    def test_separate_scrambles_average_absolute_currents(self):
        src = beam("B")["source"]
        runs = [dict(source_sha256="tip", solution_sha256="sol", electrode_request_sha256="req",
                     sample_z_mm=1599.2, field_sha256="B", relay_sha256="set", emitted_nA=15000.,
                     emitted=2097152, sample=1600000, C2_transmitted=1600000, gun_exit=1800000,
                     gun_exit_nA=10., source_sampling=r, sample_nA=r["sample_pA"]*.001)
                for r in src["runs"]]
        validate_source(src, runs)
        for bad in (src | dict(sample_pA=1541.), src | dict(count=2097152), src | dict(sample=3199998)):
            with self.assertRaises(ValueError):
                validate_source(bad, runs)
        with self.assertRaises(ValueError):
            validate_source(src, runs[::-1])
        with self.assertRaises(ValueError):
            validate_source(src, [runs[0], runs[1] | dict(field_sha256="other")])

    def test_equal_tip_different_survivors(self):
        a, b = beam("first"), beam("second")
        b["source"]["sample"] += 32
        b["source"]["runs"][1]["sample_pA"] += .4
        b["source"]["sample_pA"] += .2
        b["wave"]["sample_pA"] += .2
        result = compare(a, b)
        self.assertAlmostEqual(result["after"]["sample_pA"], 770.7)
        self.assertAlmostEqual(result["after"]["order5_to_9_pm"], 255**.5)
        self.assertEqual(result["after"]["d95_pm"], 800.)

    def test_comparison_rejects_unmatched_inputs_and_failed_constraints(self):
        a, b = beam("first"), beam("second")
        for path, value in ((("source", "runs", 0, "gun_cache_sha256"), "other"),
                            (("source", "runs", 1, "sample_pA"), 760.),
                            (("wave", "modes"), 64), (("source", "sample"), 2000000),
                            (("validation", 0, "waists_mm"), [600., 1200.]),
                            (("foil_diameter_um",), 90.), (("field_sha256",), "first"),
                            (("ray", "alpha95_mrad"), 28.9)):
            bad = deepcopy(b)
            part = bad
            for key in path[:-1]:
                part = part[key]
            part[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                compare(a, bad)
