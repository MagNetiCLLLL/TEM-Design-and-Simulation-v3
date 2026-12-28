"""Pair per-scramble diagnostics with the exact transported populations."""
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.nanoprobe_total_field import dual_seed_check as seeds


class SeedChecks(unittest.TestCase):
    def test_swapped_landings_and_wrong_current_are_rejected(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(seeds.dual, "compare"):
            root = Path(tmp)
            work = root/"per_seed"
            work.mkdir()
            for side in ("before", "after"):
                runs, validation = [], []
                for seed in seeds.nw.FOUR_DUAL_SEEDS:
                    entry = dict(seed=seed, gun_cache_sha256=str(seed), sample_pA=777.)
                    origin = dict(landings_sha256=f"{side}-{seed}")
                    runs.append(entry)
                    validation.append(origin)
                    path = work/f"{side}-{seed}.json"
                    row = dict(**entry, **origin, field_sha256=side)
                    seeds.nw._save(path, row)
                wave = root/(side+"wave")/"wave"
                wave.mkdir(parents=True)
                seeds.nw._save(wave/"report.json", dict(field_sha256=side, source=dict(runs=runs),
                                                       validation=validation))
            self.assertEqual(len(seeds.assemble(root, work)["pairs"]), 4)
            for key, value in (("landings_sha256", "before-52798"), ("sample_pA", 776.)):
                path.unlink()
                seeds.nw._save(path, {**row, key: value})
                with self.assertRaisesRegex(ValueError, "Unmatched seed"):
                    seeds.assemble(root, work)
