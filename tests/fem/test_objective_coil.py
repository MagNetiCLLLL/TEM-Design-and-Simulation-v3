"""FEM objective source normalization, vacuum continuation and independent excitation."""
import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from temsim.fem import objective_coil as c
from temsim.fem.objective_field import add_at_nodes
from tools.nanoprobe_total_field.flux_wave import _image_cost
from tools.nanoprobe_total_field.objective_coil_solve import RINGS, _shape


class ObjectiveCoilTests(TestCase):
    def test_ring_continuation_restores_focus_and_rejects_degenerate_branch(self):
        from contextlib import redirect_stdout
        from io import StringIO
        from tools.nanoprobe_total_field.objective_coil_sweep import continuation

        def linear(amps, scale):
            return dict(paraxial_focus_offset_nm=1000.*(amps+2.*scale)-1.,
                        cc_mm=1.+scale, pencils=[dict(rms_angle_mrad=.02)])

        with redirect_stdout(StringIO()):
            rows = continuation(linear, -2., 4)
            np.testing.assert_allclose([r["series_A"] for r in rows], np.linspace(-2., 0., 5), atol=1.e-7)
            np.testing.assert_allclose([r["paraxial_focus_offset_nm"] for r in rows], -1., atol=1.e-4)
            with self.assertRaisesRegex(ValueError, "Degenerate"):
                continuation(lambda amps, scale: linear(-2., scale), -2., 4)
            with self.assertRaises(ValueError):
                continuation(linear, -2., 0)

    def test_quadratic_triangle_basis_and_sources(self):
        nodes = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                          [.5, .5, 0.], [0., .5, .5], [.5, 0., .5]])
        np.testing.assert_array_equal(_shape(nodes), np.eye(6))
        with np.load(c.BASIS) as src:
            meta = json.loads(str(src["metadata"]))
        self.assertEqual(len(meta["iron"]), 9)
        self.assertGreater(meta["nodes"], 400000)
        self.assertLess(max(meta["relative_residuals"]), 1.e-8)
        np.testing.assert_array_equal(meta["rings_mm"], RINGS)
        np.testing.assert_allclose(meta["integrated_turns"], [1160.]+[1.]*7, rtol=1.e-11)
        for lo, hi, r, outer in RINGS:
            self.assertGreater(r, 2.88)
            self.assertTrue(hi <= -.92 or lo >= 2.90)
            self.assertGreater(outer, r)
            self.assertLess(lo, hi)

    def test_vector_potential_has_correct_sign_units_and_axis_limit(self):
        z = np.array([c.CENTER_MM, c.CENTER_MM+1.])
        r = np.array([0., .02, 1., 2.82])
        # A_phi = B0 r/2. The stored potential is in T m at 2.82 mm.
        field = np.zeros(2, complex)
        field[0] = -.00282
        br, bz, a = c.response(z, r, field)
        np.testing.assert_allclose(a, np.broadcast_to(-.001*r, a.shape), atol=1.e-16)
        np.testing.assert_array_equal(br, 0.)
        np.testing.assert_allclose(bz, -2.)
        field[1] = 1.e-4j
        br, bz, a = c.response(z, r, field)
        self.assertGreater(br[0, -1], 0.)
        np.testing.assert_array_equal(br[:, 0], 0.)
        self.assertAlmostEqual(bz[0, -1], -2.)

    def test_divergence_and_curl_including_edge_flux(self):
        z = np.r_[c.START_MM+.4, c.CENTER_MM+np.array([-4., -2., -1., 0.])]
        r = np.array([.03, .13, .8, 1.4])
        spectrum = c.read_basis() @ np.array([-50., -21000., -11000., -7000., 55000., 10000., -2000., -3000.])
        def b(zz, rr):
            return c.component(zz*.001, rr*.001, 8, spectrum)[:, :, 0][:, :, [0, 2]]
        def diff(along_z):
            h = .0003
            def sample(k):
                return b(z+h*k, r) if along_z else b(z, r+h*k)
            return (sample(-2)-8*sample(-1)+8*sample(1)-sample(2))/(12*h)
        dr, dz = diff(False), diff(True)
        np.testing.assert_allclose(dr[:, :, 0]+b(z, r)[:, :, 0]/r+dz[:, :, 1], 0., atol=2.e-8)
        # The vacuum curl constraint applies inside the untapered window.
        np.testing.assert_allclose(dz[1:, :, 0]-dr[1:, :, 1], 0., atol=2.e-8)

    def test_main_packs_replaced_and_substeps_block_invariant(self):
        z = .001*np.linspace(1586., 1600., 54)
        r = .001*np.linspace(0., 2.88, 5)
        shape = (len(z), len(r), 12, 3)
        table = dict(field_sha=np.array("background"), polar_field_T=np.zeros(shape), z_m=z, radii_m=r)
        currents = {"objective_lens/a": -43., "objective_lens/b": -43., "mini": 11.}
        def compose(current):
            self.assertEqual(current, {"objective_lens/a": 0., "objective_lens/b": 0., "mini": 11.})
            return table
        window = dict(window_from_tip_mm=[c.START_MM, 1610.17], bore_radius_mm=2.88,
                      gap_from_tip_mm=[1596.5, 1601.9])
        study = SimpleNamespace(compose=compose, windows=dict.fromkeys(currents, window))
        spec = c.specification(-43., np.arange(7)*1.e3)
        trial = c.apply_coils(study, currents, spec)
        field = np.zeros(shape)
        for i in range(0, len(z), 7):
            add_at_nodes(trial, z[i:i+7], field[i:i+7])
        np.testing.assert_allclose(field, trial["polar_field_T"], atol=1.e-12)
        np.testing.assert_array_equal(field[z < c.START_MM*.001], 0.)
        np.testing.assert_array_equal(table["polar_field_T"], 0.)
        for bad in (dict(spec, main_A=-40.), dict(spec, basis_sha256="invalid"), dict(spec, rk_substeps=0)):
            with self.assertRaises(ValueError):
                c.apply_coils(study, currents, bad)
        with self.assertRaises(ValueError):
            c.specification(-43., [1.]*6)

    def test_absolute_tail_gradient(self):
        x = .04*np.arange(-32, 32)
        cost = _image_cost(x, [1., 3., 2., .2, 1., .4, .7, 1., .12, .20])
        rng = np.random.default_rng(434)
        image = (rng.random((64, 64))+1.)/4096.
        direction = rng.standard_normal(image.shape)/4096.
        _, gradient = cost(image)
        h = 1.e-5
        measured = (cost(image+h*direction)[0]-cost(image-h*direction)[0])/(2*h)
        self.assertAlmostEqual(measured, float((gradient*direction).sum()), places=8)
