"""Absolute currents, identities and constrained geometric beam validation."""
import json
from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from tools.nanoprobe_total_field import geometric_population as pool


def bundle(n, accepted):
    return (np.zeros((len(accepted), 10)), np.array(accepted, dtype=int),
            np.full(n, 1./n), np.arange(n)//2)


def gun(count):
    interval = dict(status="PASS", median_crossings=1, particles=count, bounds_mm=[0., 450.],
                    between=["tip", "gun_exit"], current_share_by_crossings={"1": 1.})
    return dict(status="PASS", intervals=dict(tip_to_gun_exit=interval))


class GeometricPopulationTests(unittest.TestCase):
    def test_outer_validation_adds_one_distinct_held_out_scramble(self):
        extra = Path("gun54863.npz")
        self.assertEqual(pool._runs(None), pool.RUNS)
        runs = pool._runs(extra)
        self.assertEqual(runs[:-1], pool.RUNS)
        self.assertEqual(runs[-1], (262144, 54863))
        self.assertEqual(sum(n for n, _ in runs), 2097152)
        self.assertEqual(len({seed for _, seed in runs}), 4)
        original = json.loads(pool.BASIS.with_name("proposal.json").read_bytes())
        with self.assertRaisesRegex(ValueError, "held-out"):
            pool._check_plan(original | {"seed": 54863}, original, extra_cache=extra)

    def test_pool_keeps_source_parent_ids_and_weights_before_losses(self):
        a, b = bundle(4, [0, 1]), bundle(8, [0, 1, 6])
        exits, ids, weights, parents = pool._pool_rays([a, b], 1.)
        self.assertEqual(len(exits), 5)
        np.testing.assert_array_equal(ids, [0, 1, 4, 5, 10])
        np.testing.assert_array_equal(parents[ids], [0, 0, 0, 0, 3])
        np.testing.assert_allclose(weights, np.full(12, 1./12))
        self.assertAlmostEqual(weights[ids].sum(), 5./12)
        self.assertAlmostEqual(a[2].sum(), 1.)
        self.assertAlmostEqual(b[2].sum(), 1.)

    def test_invalid_exit_ids_or_renormalized_subsets_fail(self):
        for bad in ([0, 0], [0, 4], [-1, 0], [2, 1]):
            with self.assertRaises(ValueError):
                pool._pool_rays([bundle(4, bad)], 1.)
        with self.assertRaises(ValueError):
            pool._pool_rays([bundle(4, [0, 2])], 2.)

    def test_condenser_and_integration_guards(self):
        original = json.loads(pool.BASIS.with_name("proposal.json").read_bytes())
        pool._check_plan(original, original)
        for change in (dict(foil_diameter_um=2.8), dict(c1_diameter_um=180.),
                       dict(seed=pool.RUNS[2][1]), dict(lenses_A=original["lenses_A"] | {"C2": 1.}),
                       dict(objective_field=original["objective_field"] | {"rk_substeps": 1})):
            with self.assertRaises(ValueError):
                pool._check_plan(original | change, original)

    def test_trial_archive_preserves_disjoint_ray_ranges_and_current_contributions(self):
        plan = pool.BASIS.with_name("proposal.json")
        runs = ((4, 51), (8, 31))
        bunch = pool._pool_rays([bundle(n, [0, 1]) for n, _ in runs], 1.)
        rows = [dict(emitted=n, seed=seed) for n, seed in runs]
        source = {}, bunch, dict(clear_diameter_um=200.), rows

        def trace(profile, mesh, table, rays, foil, output):
            self.assertTrue(mesh["capture_large_angle_entrance"])
            _, ids, weights, parents = rays
            np.savez(output/"landings.npz", parent_ids=parents[ids], ray_ids=ids, current_uA=weights[ids])
            np.savez(output/"paths.npz", source_ids=ids)
            return dict(sample=len(ids), sample_nA=float(weights[ids].sum()*1.e3), C2_transmitted=len(ids),
                        geometric_probe=dict(alpha95_mrad=35.),
                        large_angle_crossovers=dict(status="PASS", intervals=dict(main=dict(waist_z_mm=list(range(5))))))

        with (tempfile.TemporaryDirectory() as folder, patch.object(pool, "RUNS", runs),
              patch.object(pool, "prepare", return_value=source), patch.object(pool, "trace", trace),
              patch.object(pool, "trial_fields", return_value=({}, 2.85)),
              patch.object(pool, "refine_mesh", side_effect=lambda mesh, spec: mesh),
              patch.object(pool, "restrict_aperture"), patch("builtins.print")):
            dest = Path(folder)/"beam"
            result = pool.validate(plan, dest, [])
            self.assertEqual(json.loads((dest/"result.json").read_text()), result)
            self.assertEqual(result["landings_sha256"], sha256((dest/"landings.npz").read_bytes()).hexdigest())
            self.assertEqual(result["illumination"]["count"], 12)
            self.assertEqual([row["ray_id_start"] for row in rows], [0, 4])
            self.assertAlmostEqual(sum(row["contribution_pA"] for row in rows), 1.e6/3.)
            with self.assertRaises(FileExistsError):
                pool.validate(plan, dest, [])

    def test_cache_and_gun_metadata_must_agree_across_scrambles(self):
        runs = [(4, 51), (8, 31), (4, 42)]
        stops = ["a", "a", "a", "a"]
        crossing = [gun(2) for _ in stops]
        with tempfile.TemporaryDirectory() as folder, patch.object(pool, "RUNS", runs):
            paths = [Path(folder)/f"run-{seed}.npz" for _, seed in runs]
            extra = Path(folder)/"run-59.npz"

            def incident(profile, path, n, seed, diameter):
                i = [*paths, extra].index(path)
                identity = dict(stops=stops[i], seed=seed, launches=str(seed))
                np.savez(path, identity=json.dumps(identity), checksum=str(i))
                mesh = dict(z=np.array([.45, 1.5]), radius=np.array([.01]), gun_crossovers=crossing[i])
                c1 = dict(stop_index=22, clear_diameter_um=diameter, start_mm=444.9, stop_mm=445.1,
                          intercepted=n-2, intercepted_nA=(n-2)*1000./n)
                return mesh, None, bundle(n, [0, 1]), c1

            profile = dict(source_current_uA=1.)
            with patch.object(pool, "incident", incident):
                mesh, rays, c1, rows = pool.prepare(profile, paths)
                self.assertEqual(len(rays[1]), 6)
                self.assertEqual(c1["intercepted"], 10)
                self.assertAlmostEqual(c1["intercepted_nA"], 625.)
                self.assertEqual([r["seed"] for r in rows], [51, 31, 42])
                self.assertEqual(mesh["gun_crossovers"]["intervals"]["tip_to_gun_exit"]["particles"], 6)
                with patch.object(pool, "EXTRA_RUN", (4, 59)):
                    m, pooled, stop, cohort = pool.prepare(profile, paths, extra_cache=extra)
                    self.assertEqual([r["seed"] for r in m["population"]["runs"]], [51, 31, 42, 59])
                    self.assertEqual([r["weight"] for r in cohort], [.2, .4, .2, .2])
                    self.assertEqual(stop["intercepted"], 12)
                    self.assertAlmostEqual(stop["intercepted_nA"], 600.)
                    self.assertAlmostEqual(pooled[2].sum(), 1.)
                    np.testing.assert_array_equal(pooled[1], [0, 1, 4, 5, 12, 13, 16, 17])
                    np.testing.assert_array_equal(pooled[3][:16], rays[3])
                    self.assertEqual(m["gun_crossovers"]["intervals"]["tip_to_gun_exit"]["particles"], 8)
                    with self.assertRaisesRegex(ValueError, "distinct"):
                        pool.prepare(profile, paths, extra_cache=paths[2])
                with self.assertRaisesRegex(ValueError, "distinct"):
                    pool.prepare(profile, [paths[0]]*3)
                stops[2] = "b"
                with self.assertRaisesRegex(ValueError, "stops"):
                    pool.prepare(profile, paths)
                stops[2] = "a"
                crossing[1]["status"] = "FAIL"
                with self.assertRaisesRegex(ValueError, "one-crossover"):
                    pool.prepare(profile, paths)
