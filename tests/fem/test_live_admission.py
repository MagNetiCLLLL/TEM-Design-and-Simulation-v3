"""GUI worker retries must respect the original resource limits."""
import os
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch, Mock

from temsim.fem import resources
from tools.nanoprobe_total_field import live_paths, live_schedule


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

    def test_headroom_excludes_only_admitted_workers(self):
        self.busy.return_value = 90.
        self.proc.cpu_percent.return_value = 160.
        monitor = live_paths._Headroom(2)
        self.assertEqual(monitor.sample(), 50.)
        self.proc.cpu_percent.return_value = 360.
        self.assertEqual(monitor.sample(), 40.)
        self.busy.return_value = 15.
        self.assertEqual(monitor.sample(), 0.)

    def test_interactive_migration_respects_pool_and_active_thread_count(self):
        backend = sys.modules["numba"]
        backend.get_num_threads.return_value = 2
        live_paths._interactive_affinity([1, 3])
        self.proc.cpu_affinity.assert_not_called()
        live_paths._interactive_affinity([1, 3, 5, 7, 9])
        self.proc.cpu_affinity.assert_called_once_with([3, 5, 7, 9])
        backend.set_num_threads.assert_not_called()

    def test_import_interval_is_used_only_for_the_first_long_sample(self):
        self.clock.monotonic.return_value = 1.
        self.busy.side_effect = [98., 20.]
        resources.limit_worker(wait_for_capacity=True, preview=True, sample_started=.3)
        self.assertEqual([c.kwargs["interval"] for c in self.busy.call_args_list], [None, .35])
        self.busy.side_effect = [20.]
        resources.limit_worker(wait_for_capacity=True, preview=True, sample_started=.9)
        self.busy.assert_called_with(interval=.35)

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

    def test_only_normal_priority_background_jobs_are_demoted(self):
        with (patch.object(live_schedule.sys, "platform", "win32"),
              patch.object(resources.psutil, "NORMAL_PRIORITY_CLASS", 32, create=True),
              patch.object(resources.psutil, "BELOW_NORMAL_PRIORITY_CLASS", 16384, create=True)):
            self.proc.nice.return_value = 32
            live_schedule.background_census()
            self.proc.nice.assert_called_with(16384)
            self.proc.nice.reset_mock()
            self.proc.nice.return_value = 64
            live_schedule.background_census()
            self.proc.nice.assert_called_once_with()
            self.proc.nice.side_effect = resources.psutil.AccessDenied()
            live_schedule.background_census()

    def test_active_drag_borrows_only_admitted_cores_until_idle_or_done(self):
        cpus = [0, 2, 4, 6, 8, 10]
        share = live_schedule.ColumnShare(cpus, Path("."))
        share.marker = Mock()
        threads = sys.modules["numba"].set_num_threads
        with patch.object(live_schedule, "time") as clock:
            clock.time.return_value = 30.
            share.marker.stat.return_value.st_mtime = 29.9
            share()
            share()
            self.proc.cpu_affinity.assert_called_once_with([0, 2])
            threads.assert_called_once_with(2)
            clock.time.return_value = 31.
            share()
            self.proc.cpu_affinity.assert_called_with(cpus)
            threads.assert_called_with(6)
            share.marker.stat.return_value.st_mtime = 31.
            share()
            share(done=True)
            self.proc.cpu_affinity.assert_called_with(cpus)
            threads.assert_called_with(6)
            self.proc.cpu_affinity.reset_mock()
            share.marker.stat.side_effect = FileNotFoundError()
            share()
            self.proc.cpu_affinity.assert_not_called()

    def test_shared_activity_expires_even_after_interrupted_previews(self):
        with patch.object(live_schedule, "time") as timer:
            timer.monotonic_ns.return_value = 1_000_000_000
            for tick, expected in ((0, False), (550_000_000, False), (550_000_001, True),
                                   (1_000_000_000, True), (1_000_000_001, False)):
                self.assertEqual(live_schedule._recent([tick]), expected)

    def test_display_monitor_yields_and_restores_without_numerical_callbacks(self):
        admitted = [0, 2, 4, 6, 8, 10]
        signal = [1]
        stop = Mock()
        stop.is_set.side_effect = [False, False, False, False, True]
        with patch.object(live_schedule, "_recent", side_effect=[True, True, False, True]):
            live_schedule._monitor(signal, admitted, stop)
        self.assertEqual([c.args[0] for c in self.proc.cpu_affinity.call_args_list],
                         [admitted[:2], admitted, admitted[:2], admitted])
        sys.modules["numba"].set_num_threads.assert_not_called()

    def test_monitor_retries_denied_mask_change_without_expanding_admission(self):
        stop = Mock()
        stop.is_set.side_effect = [False, False, True]
        self.proc.cpu_affinity.side_effect = [resources.psutil.AccessDenied(), None, None]
        with patch.object(live_schedule, "_recent", return_value=True):
            live_schedule._monitor([1], [5, 7], stop)
        self.assertEqual([c.args[0] for c in self.proc.cpu_affinity.call_args_list],
                         [[5], [5], [5, 7]])

    def test_shared_clock_changes_numba_team_only_at_safe_boundaries(self):
        threads = sys.modules["numba"].set_num_threads
        share = live_schedule.ColumnShare([2, 4, 6, 8], Path("."), [1])
        with patch.object(live_schedule, "_recent", return_value=True):
            share()
            share()
            share(done=True)
        self.assertEqual([c.args[0] for c in threads.call_args_list], [1, 4])
        self.proc.cpu_affinity.assert_not_called()

    def test_monitor_disabled_for_one_core_or_missing_shared_clock(self):
        with patch.object(live_schedule, "drag_clock", return_value=None) as clock:
            with live_schedule.share_display_cores([2]) as value:
                self.assertIsNone(value)
            clock.assert_not_called()
            with live_schedule.share_display_cores([2, 4]) as value:
                self.assertIsNone(value)
            clock.assert_called_once_with()
        self.proc.cpu_affinity.assert_not_called()

    def test_skipping_older_display_work_never_interrupts_the_released_setting(self):
        marker = Mock()
        for value, skip in (("18", True), ("17", False), ("16", False), ("", False)):
            marker.read_text.return_value = value
            self.assertEqual(live_paths._superseded(marker, 17), skip)
        marker.read_text.side_effect = FileNotFoundError()
        self.assertFalse(live_paths._superseded(marker, 17))

    def test_preview_does_not_launch_more_threads_than_transport_packets(self):
        worker = sys.modules["numba"]
        for admitted, expected in [(1, 1), (2, 2), (3, 3), (4, 4), (6, 4), (12, 4)]:
            with self.subTest(admitted=admitted):
                live_paths._display_threads(admitted)
                worker.set_num_threads.assert_called_with(expected)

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
