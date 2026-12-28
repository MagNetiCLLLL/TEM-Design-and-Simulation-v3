"""Matched specimen arrivals, energy groups and physical cuts in the objective study."""
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import objective_grid, objective_wave as ow


def _record(reverse=False):
    trace = dict(C2_transmitted=2, sample=2, C2_transmitted_nA=.25, sample_nA=.25,
                 landings_sha256="test", illumination=dict(foil_diameter_um=2.85, lenses_A=dict(C1=1., C2=-2.)),
                 fixed_exit_cc=dict(schema="pencil", kinetic_energy_eV=300000., energy_offsets_eV=[0.],
                                    effective_object_mm=71.))
    rays = dict(ray_ids=np.array([4, 6]), parent_ids=np.array([2, 3]), energy_eV=np.array([3.e5, 3.e5+.3]),
                entrance=np.arange(8.).reshape(2, 4), end=np.ones((2, 4)), current_uA=np.array([.0001, .00015]))
    if reverse:
        rays = {k: v[::-1] for k, v in rays.items()}
    return trace, dict(rays, entrance_z_m=.86, axial_field_T=-2.)


def _summary():
    def side():
        return dict(wave=dict(modes=7), common_wave={}, common_arrivals={}, common_aberrations={})
    flux = dict(before_pA=250., after_pA=250., identical_arrivals=True, delta_pA=0.)
    return dict(source={}, flux=flux, common_arrivals=2, before=side(), after=side())


class ObjectiveWaveTests(unittest.TestCase):
    def test_four_radius_cuts_use_current_centroid_and_retained_corners(self):
        x = np.arange(-16, 17)*.125
        power = np.zeros((len(x), len(x)))
        power[15, 17] = 80.
        for distance, level in ((2, 4.), (4, 3.), (6, 2.), (8, .75), (14, .25)):
            power[15, 17-distance] = power[15, 17+distance] = level
        tails = ow._tails(x, power*1.e-6, [.125, -.125])
        for cut, total, peak in (("0.25", 12., 3.), ("0.50", 6., 2.), ("0.75", 2., .75), ("1.00", .5, .25)):
            row = tails[cut]
            self.assertAlmostEqual(row["fraction"], total/100.)
            self.assertAlmostEqual(row["current_pA"], total)
            self.assertAlmostEqual(row["peak_ratio"], peak/80.)
            self.assertAlmostEqual(row["peak_pA_nm2"], peak/.125**2)
            self.assertGreater(row["subpixel_fraction"], row["fraction"])
        with self.assertRaisesRegex(ValueError, "field of view"):
            ow._tails(x, power, [1.1, 0.])

    def test_matches_ids_independently_of_row_order_and_rejects_changed_inputs(self):
        report = _summary()
        a, b = _record()
        c, d = _record(reverse=True)
        ow._verify_pair(report, (a, c), (b, d))
        for key in ("ray_ids", "parent_ids", "current_uA", "energy_eV", "entrance", "entrance_z_m"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                ow._verify_pair(report, (a, c), (b, dict(d, **{key: d[key]+1})))
        c["illumination"]["foil_diameter_um"] = 2.84
        with self.assertRaisesRegex(ValueError, "C2"):
            ow._verify_pair(report, (a, c), (b, d))
        report["flux"]["identical_arrivals"] = False
        with self.assertRaisesRegex(ValueError, "population"):
            ow._verify_pair(report, (a, c), (b, d))

    def test_fine_reconstruction_uses_all_arrivals_and_compares_energy_masses(self):
        x = np.arange(-16, 16)*.125
        image = np.zeros((32, 32))
        image[16, 16] = .00025
        center = [0., 0.]
        common = dict(rays=2, sample_pA=250., alpha95_mrad=35., centroid_xy_nm=center, d50_nm=.18,
                      d95_nm=.6, third_harmonic_fraction=0., warnings=[])

        def wave(rays, energy_bins, pixels, pitch_nm):
            np.testing.assert_array_equal(rays["energy_eV"], [3.e5, 3.e5+.3])
            self.assertEqual((pixels, pitch_nm), (32, .125))
            modes = [dict(mode_id=i, effective_rays=2./energy_bins, energy_eV=300000.+i,
                          current_uA=.00025/energy_bins) for i in range(energy_bins)]
            return dict(common, modes=energy_bins, mode_diagnostics=modes), image

        with (patch.object(ow.threefold_report, "compare", return_value=(_summary(), [(x, image, center)]*2)),
              patch.object(ow, "load_profile", return_value={}),
              patch.object(ow, "trial_trace", side_effect=[_record(), _record(True)]),
              patch.object(ow, "reconstruct", side_effect=wave) as recon,
              patch("builtins.print")):
            report, maps = ow.compare("a", "b", bins=[2, 1, 1], pixels=32, pitch_nm=.125)
        self.assertEqual(recon.call_count, 4)
        self.assertEqual(len(maps), 2)
        self.assertNotIn("objective_field_schema", report)
        for side in ("before", "after"):
            self.assertEqual(report[side]["standard_wave"]["modes"], 7)
            self.assertEqual(report[side]["wave"]["modes"], 2)
            self.assertEqual([row["modes"] for row in report[side]["energy_checks"]], [1, 2])
        with self.assertRaisesRegex(ValueError, "current"):
            ow._measure(common, x, image*.99, 2, 250.)
        with self.assertRaisesRegex(ValueError, "semiangle"):
            ow._measure(dict(common, alpha95_mrad=33.99), x, image, 2, 250.)
        with self.assertRaisesRegex(ValueError, "channel"):
            ow.compare("a", "b", bins=[129])
        with self.assertRaisesRegex(ValueError, "channel"):
            objective_grid.inspect("a", "b", bins=129)

        trace, rays = _record(True)
        trace["illumination"]["objective_field"] = {"schema": "objective-coil-fem-v1"}
        with (patch.object(ow.threefold_report, "compare", return_value=(_summary(), [(x, image, center)]*2)),
              patch.object(ow, "load_profile", return_value={}),
              patch.object(ow, "trial_trace", side_effect=[_record(), (trace, rays)]),
              patch.object(ow, "reconstruct", side_effect=wave),
              patch("builtins.print")):
            report, _ = ow.compare("a", "b", bins=[96, 128], pixels=32, pitch_nm=.125)
        self.assertEqual(report["objective_field_schema"], "objective-coil-fem-v1")
        self.assertEqual(report["requested_energy_bins"], [96, 128])
        self.assertEqual(report["after"]["wave"]["modes"], 128)
