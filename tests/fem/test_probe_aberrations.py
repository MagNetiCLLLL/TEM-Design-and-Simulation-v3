"""Check FEM-only incident probe reconstruction and rotation controls."""
import unittest
import json

import numpy as np

from temsim.fem.diffraction import wavelength_nm
from temsim.fem.probe_aberrations import analyse_probe, compare_paths, polar_terms, symmetry_plan, wave_aberration
from tools.nanoprobe_total_field.probe_aberrations import nested_ids


class AberrationTests(unittest.TestCase):
    def test_known_radial_and_azimuthal_terms(self):
        # W = -2 (x^2+y^2)/2 + 7 xy + 25 (x^2+y^2)^2/4.
        scale = .03
        coeff = [-scale, -scale, 7*scale, 25*scale**3/4, 25*scale**3/2, 25*scale**3/4]
        terms = polar_terms([(2,0), (0,2), (1,1), (4,0), (2,2), (0,4)], coeff, scale)
        self.assertAlmostEqual(terms[1,0], -2)
        self.assertAlmostEqual(terms[1,2], 7j)
        self.assertAlmostEqual(terms[3,0], 25)
        self.assertAlmostEqual(terms[3,2], 0)
        self.assertAlmostEqual(terms[3,4], 0)

    def test_random_phase_roundtrip(self):
        rng = np.random.default_rng(256)
        powers = [(d-i,i) for d in range(1,7) for i in range(d+1)]
        coeff = rng.normal(size=len(powers))
        scale = .019
        uv = rng.uniform(-1,1,(127,2))
        terms = polar_terms(powers, coeff, scale)
        actual = wave_aberration(uv*scale, terms)
        expected = scale*sum(v*uv[:,0]**i*uv[:,1]**j for (i,j),v in zip(powers,coeff))
        np.testing.assert_allclose(actual, expected, atol=1.e-15)
        self.assertEqual(len(terms), 15)  # linear shift and 14 aberrations
        for invalid in (0., np.nan, -scale):
            with self.assertRaises(ValueError):
                polar_terms(powers, coeff, invalid)
        with self.assertRaises(ValueError):
            polar_terms([(7,0)], [0.], .02)

    def test_three_band_on_axis_defocus(self):
        rng = np.random.default_rng(1543)
        angle = 2*np.pi*rng.random(90)
        u = .02*np.sqrt(rng.random(90))[:,None]*np.column_stack([np.cos(angle), np.sin(angle)])
        u = np.tile(np.vstack([u,-u]),(3,1))
        energy = np.repeat([299999.7, 300000., 300000.3],180)
        self.assertGreater(wavelength_nm(energy[0]), wavelength_nm(energy[-1]))
        slopes = u/np.sqrt(1-np.sum(u*u,axis=1,keepdims=True))
        n = len(u)
        rows = dict(energy_eV=energy, parent_ids=np.arange(n)%15, current_uA=np.full(n,1.e-7),
                    axial_field_T=0., end=np.column_stack([-1.5e-9*u, slopes]), ray_ids=np.arange(n))
        data = analyse_probe(rows, pixels=128, pitch_nm=.01)
        self.assertAlmostEqual(data["sample_pA"], n*.1)
        self.assertEqual(len(data["bands"]),3)
        for band in data["bands"]:
            self.assertLess(band["max_unit_phasor_error"],1.e-10)
            self.assertEqual(band["parents"],15)
            self.assertAlmostEqual(band["terms"]["C10"]["value_nm"],-1.5)
            self.assertLess(band["terms"]["C10"]["jackknife_nm"],1.e-10)
        json.dumps(data,allow_nan=False)
        rows["parent_ids"] = np.zeros(n,int)
        with self.assertRaisesRegex(ValueError, "two emitter parents"):
            analyse_probe(rows,pixels=128,pitch_nm=.01)

    def test_plan_inverts_emission_including_off_axis_position(self):
        cap = dict(apex_radius_nm=100., emission_support_radius_nm=98.)
        plan = symmetry_plan()
        self.assertEqual(len(plan), 192)
        for a,b in zip(plan[::2],plan[1::2],strict=True):
            np.testing.assert_allclose(a.phase(cap)*[-1,-1,1,-1,-1,1],b.phase(cap),atol=1.e-20)

    def test_diagnostic_distinguishes_odd_fields_from_asymmetric_stops(self):
        def track(xy):
            return (np.column_stack([xy, np.zeros(3), np.arange(3.)]),
                    dict(component="sample", emission={}, outcome="reached_specimen", final_energy_ev=3.e5))
        rays = [track([1.,1.,1.]),track([-1.,-1.,-.9])]
        controls = [track([1.,1.,.9]),track([-1.,-1.,-1.])]
        result = compare_paths(rays,controls,1.5)
        self.assertTrue(result["passed"])
        self.assertEqual(result["max_rotated_pm"],0.)
        self.assertGreater(result["max_unrotated_sample_vector_sum_pm"],0.)
        controls[0][0][1,0] += 1.e-6
        self.assertFalse(compare_paths(rays,controls,1.5)["passed"])
        controls[0] = track([1.,1.,.9])
        controls[1][1]["component"] = "C2"
        self.assertFalse(compare_paths(rays,controls,1.5)["passed"])

    def test_prefix_retains_all_strata_and_current(self):
        ids = np.arange(8)
        full = (np.arange(48).reshape(8,6),np.ones(8),ids,ids//2)
        small = [v[::2].copy() for v in full]
        small[1] *= 2
        np.testing.assert_array_equal(nested_ids(full,small), [0,2,4,6])
        for i in range(4):
            small[i][0] += 1
            with self.assertRaises(ValueError):
                nested_ids(full,small)
            small[i][0] -= 1
