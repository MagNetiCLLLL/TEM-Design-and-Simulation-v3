"""Analytic checks for the full-bandwidth Normal fit and its paired audit."""
from copy import deepcopy
import unittest

import numpy as np

from tools.nanoprobe_total_field import normal_fit, normal_wave
from tools.nanoprobe_total_field.geometric_fit import GeometricResidual


class NormalWaveTests(unittest.TestCase):
    def test_signed_sixfold_modes_match_the_search_and_independent_projection(self):
        # In the radial basis, conjugate(z)^5 gives order -6 and z^7 gives +6.
        # The uniform disk RMS of a unit-amplitude r^n term is 1/sqrt(n+1).
        nodes, areas = np.polynomial.legendre.leggauss(10)
        radii = np.sqrt((1.+nodes)/(1.+nodes[-1]))
        z = np.repeat(radii, 48)*np.tile(np.exp(2j*np.pi*np.arange(24)/24.).repeat(2), 10)
        w = np.repeat(areas, 48)/96.
        de = np.tile([-.3, .3], len(z)//2)
        offset = ((.003+.004j)*z.conj()**5 + (.012-.005j)*z**7
                  + .016*z.conj()**2 + .04*de*z)
        v = np.column_stack((z.real, z.imag))
        slopes = .030*v/np.sqrt(1.-(.030*abs(z[:, None]))**2)
        end = np.column_stack((offset.real*1.e-9, offset.imag*1.e-9, slopes))
        inc = np.column_stack((v*0., v*1.e-4))
        energy = 300000.+de
        result = normal_wave.geometry(dict(end=end, entrance=inc, current_uA=w,
                                           axial_field_T=0., energy_eV=energy))
        expected = [.005/np.sqrt(6.), .013/np.sqrt(8.)]
        measured = [result["sixth_modes_rms_nm"][m] for m in ("-6", "6")]
        np.testing.assert_allclose(measured, expected, atol=1.e-12)
        self.assertAlmostEqual(result["sixfold_rms_nm"], np.linalg.norm(expected), places=11)
        self.assertAlmostEqual(result["threefold_rms_nm"], .016/np.sqrt(3.), places=11)
        self.assertAlmostEqual(result["high_order_rms_nm"], np.linalg.norm(expected), places=11)
        projection = GeometricResidual(inc, energy, w).projection
        signed = normal_fit.sixfold_rows(projection) @ offset
        np.testing.assert_allclose(np.linalg.norm(signed.reshape(2, -1), axis=1), expected, atol=1.e-12)

    def test_annular_harmonics_do_not_cancel_between_rings(self):
        x = np.arange(-12, 13)*.01
        im = np.zeros((len(x), len(x)))
        # Opposite spots at equal radius interfere with opposite signs in m=3
        # and equal signs in m=6. The center contributes only to the denominator.
        im[12, [16, 8, 3, 12]] = [3., 1., 2., 4.]
        got = normal_wave.harmonics(x, im, (0., 0.))
        np.testing.assert_allclose(got, [.4, .6], atol=1.e-14)
        np.testing.assert_allclose(normal_wave.harmonics(x, 1.e-6*im.T, (0., 0.)), got, atol=1.e-14)

    def test_split_harmonics_equal_explicit_fine_sampling_at_translated_center(self):
        x = np.arange(-5, 6)*.009
        im = np.random.default_rng(12).random((len(x), len(x)))
        center = (.0071, -.0134)
        fine = (x[:, None]+.009*(np.arange(4)-1.5)/4.).ravel()
        expanded = im.repeat(4, axis=0).repeat(4, axis=1)/16.
        np.testing.assert_allclose(normal_wave.harmonics(x, im, center, divisions=4),
                                   normal_wave.harmonics(fine, expanded, center), atol=1.e-13)

    def test_image_gradient_for_containment_harmonics_and_remote_peaks(self):
        rng = np.random.default_rng(931)
        x = np.arange(-48, 49)*.023
        im = rng.uniform(.2, 1., (len(x), len(x)))
        im /= im.sum()
        step = rng.normal(size=im.shape)*im
        step -= step.mean()
        eps = 1.e-5
        for k in range(11):
            with self.subTest(term=k):
                cost = normal_fit.image_cost(x, np.eye(11)[k])
                numerical = (cost(im+eps*step)[0]-cost(im-eps*step)[0])/(2*eps)
                analytic = float(np.sum(cost(im)[1]*step))
                np.testing.assert_allclose(analytic, numerical, atol=1.e-9, rtol=1.e-6)

    def test_beam_guard_rejects_broken_pairs_and_lost_current(self):
        rays = dict(ray_ids=np.array([0, 1, 4, 5]), parent_ids=np.array([7, 7, 9, 9]),
                    current_uA=1.e-6*np.array([1., 1., 2., 2.]), entrance_z_m=.860,
                    entrance=np.zeros((4, 4)), end=np.zeros((4, 4)), energy_eV=np.full(4, 300000.))
        report = dict(sample=4, emitted=8, C2_transmitted=4, sample_nA=.006, C2_transmitted_nA=.006,
                      source_sampling=dict(base_count=8, azimuths=1, base_c2_survivors=4))
        normal_wave._check_rays(rays, report)
        for key, value in (("ray_ids", [0, 1, 4, 7]), ("ray_ids", [0, 1, 0, 1]),
                           ("parent_ids", [7, 7, 9, 8]), ("current_uA", [1.e-6]*4),
                           ("current_uA", [0., 0., 3.e-6, 3.e-6])):
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                normal_wave._check_rays(rays | {key: np.array(value)}, report)
        for patch in (dict(C2_transmitted=6), dict(C2_transmitted_nA=.007)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                normal_wave._check_rays(rays, report | patch)

    def test_comparison_checks_incident_state_and_both_semiangles(self):
        channels = [dict(mode_id=i, energy_eV=300000.+i*.001, current_uA=135.e-6/128)
                    for i in range(128)]
        wave = dict(modes=128, pitch_nm=.004, pixels=1536, map_order=9, phase_order=12,
                    chromatic_order=3, alpha95_mrad=30., mode_diagnostics=channels, sample_pA=135.)
        source = dict(sample_pA=135., matched_sha256=dict.fromkeys(normal_wave.MATCH, "same"))
        a = dict(source=source, wave=wave, ray=dict(alpha95_mrad=30.), field_sha256="reference")
        b = deepcopy(a)
        b["field_sha256"] = "correction"
        normal_wave.paired(a, b)
        for key in normal_wave.MATCH:
            bad = deepcopy(b)
            bad["source"]["matched_sha256"][key] = "changed"
            with self.subTest(key=key), self.assertRaises(ValueError):
                normal_wave.paired(a, bad)
        for path, key, value in (("source", "sample_pA", 134.), ("wave", "pixels", 2048),
                                 ("ray", "alpha95_mrad", 28.9), ("wave", "alpha95_mrad", 31.1)):
            bad = deepcopy(b)
            bad[path][key] = value
            with self.subTest(path=path, key=key), self.assertRaises(ValueError):
                normal_wave.paired(a, bad)
        a["wave"]["modes"] = b["wave"]["modes"] = 64
        with self.assertRaises(ValueError):
            normal_wave.paired(a, b)

    def test_four_waists_must_keep_the_virtual_c2_c3_image_and_one_gun_crossing(self):
        regions = dict(c1_to_c2=[598.], c2_to_c3=[], c3_to_adl=[1010.],
                       corrector_internal=[1208.], downstream_output=[1451.])
        intervals = {k: dict(waist_z_mm=v) for k, v in regions.items()}
        gun = dict(status="PASS", intervals=dict(tip_to_gun_exit=dict(median_crossings=1)))
        trace = dict(relative_crossovers=dict(status="PASS", intervals=intervals), gun_crossovers=gun)
        self.assertEqual(normal_wave._positions(trace), [598., 1010., 1208., 1451.])
        gun["intervals"]["tip_to_gun_exit"]["median_crossings"] = 2
        with self.assertRaises(ValueError):
            normal_wave._positions(trace)
        gun["intervals"]["tip_to_gun_exit"]["median_crossings"] = 1
        regions["c3_to_adl"].clear()
        regions["c2_to_c3"].append(801.)
        with self.assertRaises(ValueError):
            normal_wave._positions(trace)
