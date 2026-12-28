"""Rotated angular quadrature has the same support, parents and current budget."""
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from temsim.optics.relative_crossovers import sampled_relative_crossover_report
from tools.nanoprobe_total_field import normal_transport as normal


class NormalTransportTests(unittest.TestCase):
    def test_shift_requires_one_changed_series_objective_and_fixed_relay(self):
        a, b = "objective_lens/p1", "objective_lens/p2"
        base = {a:-11., b:-11., "qpolx":.5}
        valid = base | {a:-10.999845, b:-10.999845}
        self.assertAlmostEqual(normal._objective_delta(base, valid), .000155)
        for bad in (base, valid | {a:-11.}, valid | {"qpolx":.1}, valid | {"extra":0.}):
            with self.assertRaises(ValueError):
                normal._objective_delta(base, bad)

    def test_shared_steps_end_before_first_changed_midpoint_or_endpoint(self):
        from copy import deepcopy
        grid = SimpleNamespace(factor=-3.e8, split=1, z=np.arange(9)*.001, aperture=np.ones(8),
                               initial=np.ones((2,4)), energy=np.ones(2), ep=np.zeros(17),
                               radii=np.ones(3), r2=np.ones(4),
                               field=np.zeros((17, 4, 2)), inner=np.zeros((17, 21, 3)))
        obs = np.array([1, 3, 6, 8])
        for change in (7, 8, 9, 10, 15, 16):
            shifted = deepcopy(grid)
            shifted.inner[change, 2, 0] = 1.e-50
            shifted.field[change, 2, 0] = 1.e-50
            common, separate, k, audit = normal._common_section(grid, shifted, obs)
            self.assertEqual(common[-1], (change-1)//2)
            self.assertEqual(common[-1], separate[0])
            np.testing.assert_array_equal(np.r_[common[:k], separate[1:]], obs)
            self.assertEqual(audit["first_changed_inner_node"], change)
        shifted.field[7, 2, 0] = 1.e-80
        self.assertEqual(normal._common_section(grid, shifted, obs)[0][-1], 3)
        shifted.field[2, 2, 0] = 1.e-80
        with self.assertRaises(ValueError):
            normal._common_section(grid, shifted, obs)

    def test_device_flags_force_cpu_replay_and_shifted_stops_fail(self):
        xy = np.ones((129, 4))
        energy = np.ones(len(xy))
        def cpu(p, e, obs):
            return p.copy(), np.where(e > 1., 1, -1), np.zeros((len(e), 2, 2))
        def device(p, e):
            flags = np.zeros(len(e), dtype=int)
            flags[1] = 1
            return p.copy(), flags, np.zeros((len(e), 2, 2))
        section = normal._Section(SimpleNamespace(trace=cpu), np.arange(2), False)
        energy[1] = 2.
        with self.assertRaisesRegex(ValueError, "relay stop"):
            section.trace(xy, energy)
        section.device = SimpleNamespace(trace=device)
        section.method.update(max_state_error=[0.]*4, max_path_error_m=0.)
        with self.assertRaisesRegex(ValueError, "relay stop"):
            section.trace(xy, energy)
        energy[1] = 1.
        section.trace(xy, energy)
        self.assertEqual(section.method["replayed"], 2)
        self.assertEqual(section.method["checked"], 65)

    def test_quadrature_refines_azimuth_but_keeps_parent_and_foil_losses(self):
        x = np.array([[4., 0., 1., 2.], [-4., 0., -1., -2.]])
        w = np.array([.5, .5, 2., 2.])
        energy = np.array([1., 1.])
        parents = np.array([21, 21, 45, 45])
        out = normal._expand(x, np.array([2, 3]), energy, w, parents, 16)
        self.assertEqual(out["entrance"].shape, (32, 4))
        np.testing.assert_allclose(out["entrance"][16], [0., 4., -2., 1.], atol=1.e-14)
        np.testing.assert_array_equal(out["ray_ids"] // len(w), np.arange(16).repeat(2))
        np.testing.assert_array_equal(out["parent_ids"], np.full(32, 45))
        np.testing.assert_array_equal(out["current_uA"], np.full(32, .125))
        self.assertEqual(out["current_uA"].sum(), 4.)
        self.assertEqual(len(np.unique(out["entrance"], axis=0)), 32)
        for ids in ([0, 3], [3, 2]):
            with self.assertRaises(ValueError):
                normal._expand(x, np.array(ids), energy, w, parents, 16)

    def test_rotations_must_preserve_grid_and_pre_c3_polar_field(self):
        a = np.arange(32)*np.pi/16
        field = np.zeros((5, 3, 32, 3))
        field[..., 0] = np.cos(a)
        field[..., 1] = np.sin(a)
        field[..., 2] = 3.
        normal._symmetry(field, 16)
        with self.assertRaises(ValueError):
            normal._symmetry(field, 3)
        for k in range(3):
            broken = field.copy()
            broken[3, 2, 1, k] += 1.e-5
            with self.assertRaises(ValueError):
                normal._symmetry(broken, 16)

    def test_orbit_moments_equal_explicit_weighted_rotations_after_each_stop(self):
        rng = np.random.default_rng(423)
        x = rng.normal(size=(8, 12, 2))
        x[4:, 1] = np.nan
        x[6:, 4] = np.nan
        w = np.arange(1., 13.)
        for n in (1, 2, 16):
            moments = normal._covariances(x, w, n, 2)
            for j in range(6):
                for d in range(3):
                    live = np.isfinite(x[j+d, :, 0])
                    orbit = []
                    for k in range(n):
                        a = k*np.pi/n
                        r = np.array([[np.cos(a), np.sin(a)], [-np.sin(a), np.cos(a)]])
                        orbit.append(x[j, live] @ r)
                    positions = np.concatenate(orbit)
                    expected = np.cov(positions.T, aweights=np.tile(w[live]/n, n), ddof=0)
                    np.testing.assert_allclose(moments[d,j], expected, rtol=2.e-14, atol=1.e-14)

    def test_waists_and_brackets_match_the_default_detector(self):
        xy = np.array([[-1, 0], [1, 0], [0, -1], [0, 1]])
        paths = (xy[None]*np.array([4, 3, 2, 1, 2, 3, 4])[:, None, None]).astype(np.float32)
        z = np.arange(len(paths), dtype=float)
        w = np.array([1., 1., 2., 2.])
        regions = dict(one=dict(bounds_mm=[0., 6.], expected_count=1))
        direct = sampled_relative_crossover_report(z, paths.swapaxes(0,1), w, regions=regions)
        for upstream, n in ((False, 1), (True, 16)):
            report = normal._waists(z, paths, w, regions, upstream=upstream, turns=n)
            self.assertEqual(report["status"], "PASS")
            self.assertEqual(direct["intervals"], report["intervals"])

    def test_cache_rejects_changes_in_prefix_fields_and_files(self):
        def trace(start, energy, obs):
            return start, np.full(len(start), -1), np.zeros((len(start), len(obs), 2), np.float32)
        g = SimpleNamespace(z=np.linspace(.45, .86, 10), aperture=np.ones(9), field=np.ones((19, 4)),
                            initial=np.ones((3, 4)), energy=np.ones(3), radii=np.arange(5.),
                            factor=1., r2=np.arange(4.), inner=np.ones((19, 2)), trace=trace)
        with TemporaryDirectory() as d:
            folder = Path(d)/"cache"
            obs = np.arange(10)
            normal._prefix(g, obs, folder)
            normal._prefix(g, obs, folder)
            g.field[2,0] += .1
            with self.assertRaisesRegex(ValueError, "prefix"):
                normal._prefix(g, obs, folder)
            g.field[2,0] = 1.
            (folder/"at.npy").write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Corrupt"):
                normal._prefix(g, obs, folder)
