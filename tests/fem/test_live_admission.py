"""GUI worker retries must respect the original resource limits."""
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch, Mock

from temsim.fem import resources
from tools.nanoprobe_total_field import live_paths


class LiveAdmissionTests(unittest.TestCase):
    def setUp(self):
        self.proc = self.enterContext(patch.object(resources.psutil, "Process")).return_value
        self.proc.cpu_affinity.return_value = [0, 1, 2, 3]
        self.busy = self.enterContext(patch.object(resources.psutil, "cpu_percent"))
        self.memory = self.enterContext(patch.object(resources.psutil, "virtual_memory"))
        self.memory.return_value = SimpleNamespace(total=100, available=80)
        self.clock = self.enterContext(patch.object(resources, "time"))
        self.enterContext(patch("builtins.print"))
        self.enterContext(patch.object(resources.os, "cpu_count", return_value=4))
        self.enterContext(patch.dict(os.environ, {"OMP_THREAD_LIMIT": "1"}))
        backend = Mock()
        backend.get_num_threads.return_value = 4
        self.enterContext(patch.dict(sys.modules, {"numba": backend}))

    def test_wait_rechecks_cpu_and_memory_before_admission(self):
        self.clock.monotonic.side_effect = (0., 1., 3.)
        self.busy.side_effect = [98., 20., 20.]
        self.memory.side_effect = [
            SimpleNamespace(total=100, available=n) for n in (80, 20, 65)]
        self.assertEqual(resources.limit_worker(wait_for_capacity=True), ([0], 40))
        self.assertEqual(self.clock.sleep.call_count, 2)
        self.proc.cpu_affinity.assert_called_with([0])

    def test_spread_uses_distinct_cores_within_the_allowed_pool(self):
        self.proc.cpu_affinity.return_value = list(range(8))
        self.busy.return_value = 25.
        groups = [[0, 1], [2, 3], [4, 5], [6, 7]]
        with (patch.object(resources, "_physical_cores", return_value=groups),
              patch.dict(os.environ, {"OMP_THREAD_LIMIT": "4"})):
            self.assertEqual(resources.limit_worker(wait_for_capacity=True)[0], [0, 2])
            os.environ["OMP_THREAD_LIMIT"] = "4"
            self.assertEqual(resources.limit_worker(wait_for_capacity=True, preview=True)[0], [0, 2])
            self.assertEqual(resources._spread([0, 1, 2]), [0, 1, 2])
            self.busy.return_value = 50.
            os.environ["OMP_THREAD_LIMIT"] = "4"
            self.assertEqual(resources.limit_worker(wait_for_capacity=True, preview=True)[0], [2])

    def test_preview_can_recover_only_the_original_pool_when_calibration_finishes(self):
        worker = sys.modules["numba"]
        worker.get_num_threads.return_value = 1
        session = Mock()
        with patch.object(resources.os, "cpu_count", return_value=12):
            live_paths._resume([2, 4, 6, 8], session, 96.)
            live_paths._resume([2, 4, 6, 8], session, 64.)
            self.proc.cpu_affinity.assert_not_called()
            worker.set_num_threads.assert_not_called()
            live_paths._resume([2, 4, 6, 8], session, 50.)
            self.proc.cpu_affinity.assert_called_once_with([4, 6, 8])
            worker.set_num_threads.assert_called_once_with(3)
            session.bundle.enable_parallel_updates.assert_called_once_with()

    def test_reject_after_deadline_and_immediately_for_ordinary_cli(self):
        self.busy.return_value = 98.
        self.clock.monotonic.side_effect = [0., 90., 0., .5]
        for enabled in (True, False):
            with self.assertRaisesRegex(RuntimeError, "headroom"):
                resources.limit_worker(wait_for_capacity=enabled)
        self.clock.sleep.assert_not_called()
        self.assertEqual(self.busy.call_count, 2)
        self.assertTrue(all(not c.args for c in self.proc.cpu_affinity.call_args_list))
