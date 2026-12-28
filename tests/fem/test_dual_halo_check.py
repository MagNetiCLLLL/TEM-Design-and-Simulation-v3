"""The gun census and the two specimen traces must share the very same electrons."""
import unittest
from pathlib import Path

import numpy as np

from tools.nanoprobe_total_field.dual_halo_check import verify_survivors
from tools.nanoprobe_total_field.verify_dual_halo import WORKERS, jobs
from tools.nanoprobe_total_field.normal_wave import AZIMUTHS, BASE_COUNT, EXTENDED_DUAL_SEEDS, FOUR_DUAL_SEEDS


class DualHandoffTests(unittest.TestCase):
    def setUp(self):
        self.gun = dict(source_ids=np.array([0, 1, 4, 5]), current_uA=np.array([2., 2., 3., 3.]),
                        parent_ids=np.array([4, 4, 8, 8]))
        self.column = dict(ray_ids=np.array([1, 5]), current_uA=np.array([2., 3.]),
                           parent_ids=np.array([4, 8]), energy_eV=np.array([300000., 300001.]),
                           end=np.zeros((2, 4)), axial_field_T=np.array(2.0))

    def test_compare_only_gun_survivors_transmitted_to_specimen(self):
        audit = verify_survivors(self.gun, self.column, self.column.copy())
        self.assertEqual(audit["gun_exit_matched"], 2)

    def test_reject_misjoins_and_reweighting(self):
        for key, values in (("ray_ids", [2, 5]), ("ray_ids", [1, 7]), ("ray_ids", [1, 1]),
                            ("parent_ids", [8, 4]), ("current_uA", [3., 2.])):
            altered = dict(self.column, **{key: np.array(values)})
            with self.subTest(key=key, values=values), self.assertRaises(ValueError):
                verify_survivors(self.gun, altered, altered.copy())

    def test_compare_final_state_and_energy(self):
        for key in ("end", "energy_eV", "axial_field_T"):
            altered = {**self.column, key: self.column[key]+1.e-7}
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_survivors(self.gun, self.column, altered)

    def test_reproduction_pairs_the_same_gun_populations(self):
        for cuda in (False, True):
            for four in (False, True):
                with self.subTest(cuda=cuda, four=four):
                    self.check_plan(cuda=cuda, four=four)

    def check_plan(self, *, cuda, four):
        out = Path("fresh")
        seeds = (1249,) + (FOUR_DUAL_SEEDS if four else EXTENDED_DUAL_SEEDS)
        plan = list(jobs(out, cuda=cuda, four=four))
        self.assertTrue(all((WORKERS/f"{job[0]}.py").is_file() for job in plan))
        launches = [job for job in plan if job[0] == "normal_transport"]
        self.assertEqual(len(launches), 2*len(seeds))
        for offset, seed in enumerate(seeds):
            before, after = launches[offset], launches[offset+len(seeds)]
            self.assertTrue(before[1].is_file() and after[1].is_file())
            self.assertEqual(before[1].parent.name, "dual_core" if four else "dual_halo")
            self.assertNotEqual(before[1], after[1])
            self.assertEqual(before[3:], after[3:])
            self.assertEqual(before[before.index("--gun-cache")+1], out/f"gun{seed}.npz")
            self.assertEqual(before[before.index("--seed")+1], seed)
            self.assertEqual(before[before.index("--count")+1], 100000 if not offset else BASE_COUNT)
            self.assertEqual(before[before.index("--azimuths")+1], 1 if not offset else AZIMUTHS)
            self.assertEqual("--cuda" in before, cuda)
        waves = [job for job in plan if job[0] == "dual_normal_wave"]
        self.assertEqual(len(waves), 4)
        self.assertTrue(all(("--four" in job) == four and ("--extended" in job) != four for job in waves))
        self.assertEqual(sum("--before" in job for job in waves), 1)
        self.assertIn("flu_screen", next(job for job in plan if job[0] == "projector_trace"))
        self.assertEqual(sum(j[0] == "projector_planes" for j in plan), int(four))
        self.assertEqual(sum(j[0] == "whole_ray_diagram" and "--imaging" in j for j in plan), int(four))
        if four:
            camera, = [j for j in plan if j[0] == "projector_trace" and "camera" in j]
            self.assertEqual(camera[camera.index("--mode")+1], "imaging")
            self.assertEqual(camera[camera.index("--target")+1], 100000)
